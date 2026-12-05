"""Shared helpers for the orchastrator experiments: event logging, vLLM metrics sampling, datasets, answer grading.

Every experiment writes runs/<exp>/<tag>/{config.json, events.jsonl, metrics.jsonl}.
- events.jsonl: one JSON row per orchestrator event (request start/end, abort, prune, keep, vote, ...). Times are
  epoch seconds ("t"), so rows from concurrent tasks and restarts line up.
- metrics.jsonl: the vLLM server's own /metrics, sampled every second (KV usage, running / waiting, preemptions,
  prefix-cache queries / hits). Measured engine state, not a model of it.
"""
import asyncio
import json
import math
import os
import re
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # repo root
RUNS = Path(os.environ.get("ORCH_RUNS", ROOT / "runs"))

MATHARENA = {"aime25": "MathArena/aime_2025", "aime26": "MathArena/aime_2026", "hmmt25": "MathArena/hmmt_feb_2025",
             "hmmt26": "MathArena/hmmt_feb_2026"}


def tag_of(model):
    return re.sub(r"[^a-z0-9]+", "_", model.split("/")[-1].lower()).strip("_")


# --------------------------------------------------------------------------------------------------- event log
class EventLog:
    def __init__(self, out_dir, config):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        cfg = self.dir / "config.json"
        if not cfg.exists():
            cfg.write_text(json.dumps({**config, "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
        self.f = open(self.dir / "events.jsonl", "a", encoding="utf-8")

    def write(self, ev, **row):
        row = {"ev": ev, "t": round(time.time(), 4), **row}
        self.f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.f.flush()
        return row

    def done(self):
        """Problems already finished (resume at problem granularity)."""
        p = self.dir / "events.jsonl"
        out = set()
        if p.exists():
            for line in open(p, encoding="utf-8"):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("ev") == "problem_end":
                    out.add(r["problem"])
        return out


# ------------------------------------------------------------------------------------------- vLLM /metrics
METRIC_KEYS = {
    "vllm:kv_cache_usage_perc": "kv_usage",
    "vllm:gpu_cache_usage_perc": "kv_usage",
    "vllm:num_requests_running": "running",
    "vllm:num_requests_waiting": "waiting",
    "vllm:num_preemptions_total": "preemptions",
    "vllm:prefix_cache_queries_total": "pc_queries",
    "vllm:prefix_cache_hits_total": "pc_hits",
    "vllm:prompt_tokens_total": "prompt_tokens",
    "vllm:generation_tokens_total": "gen_tokens",
}


def read_metrics(server):
    """Selected vLLM Prometheus counters/gauges (summed over label sets) + cache_config_info labels."""
    txt = urllib.request.urlopen(server.rstrip("/") + "/metrics", timeout=10).read().decode()
    out, cache_cfg = {}, {}
    for line in txt.splitlines():
        if not line or line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name == "vllm:cache_config_info":
            cache_cfg = dict(re.findall(r'(\w+)="([^"]*)"', line))
        key = METRIC_KEYS.get(name)
        if key:
            try:
                out[key] = out.get(key, 0.0) + float(line.rsplit(" ", 1)[1])
            except ValueError:
                pass
    return out, cache_cfg


async def sample_metrics(server, path, period=1.0, stop=None):
    """Background task: append one /metrics sample per period to path until stop is set."""
    with open(path, "a", encoding="utf-8") as f:
        while stop is None or not stop.is_set():
            try:
                m, _ = await asyncio.to_thread(read_metrics, server)
                f.write(json.dumps({"t": round(time.time(), 3), **m}) + "\n")
                f.flush()
            except Exception as e:                                       # never kill the experiment over a sample
                f.write(json.dumps({"t": round(time.time(), 3), "error": repr(e)[:200]}) + "\n")
            await asyncio.sleep(period)


def wait_up(server, model, timeout=1200):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            d = json.loads(urllib.request.urlopen(server.rstrip("/") + "/v1/models", timeout=5).read())
            ids = [m["id"] for m in d.get("data", [])]
            if model in ids:
                return
            raise SystemExit(f"{server} serves {ids}, not {model}")
        except SystemExit:
            raise
        except Exception:
            time.sleep(5)
    raise SystemExit(f"{server} not up after {timeout} s")


# ------------------------------------------------------------------------------------------------- datasets
def load_problems(name, n=0, start=0):
    """[{pid, question, answer}] for math500, math500_l5 (level 5 only) or a MathArena set (aime25, aime26, ...)."""
    import datasets
    if name in ("math500", "math500_l5"):
        d = datasets.load_dataset("HuggingFaceH4/MATH-500", split="test")
        rows = [{"pid": f"math500-{i}", "question": r["problem"], "answer": str(r["answer"]), "level": r["level"]}
                for i, r in enumerate(d) if name == "math500" or r["level"] == 5]
    elif name in MATHARENA:
        d = datasets.load_dataset(MATHARENA[name], split="train")
        rows = [{"pid": f"{name}-{r['problem_idx']}", "question": r["problem"], "answer": str(r["answer"])} for r in d]
    else:
        raise SystemExit(f"unknown problem set {name}; use math500, math500_l5 or one of {sorted(MATHARENA)}")
    rows = rows[start:]
    return rows[:n] if n else rows


# -------------------------------------------------------------------------------------------------- grading
def last_boxed(text):
    """Content of the last \\boxed{...} (balanced braces), or None."""
    if not text:
        return None
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k].strip()
    return None


def _norm(s):
    s = s.strip().strip("$").strip()
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(left|right|displaystyle|!|,|;|quad| )", "", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("^\\circ", "").replace("^{\\circ}", "")
    s = s.replace("\\%", "").replace("%", "").replace("\\$", "").replace(" ", "").rstrip(".")
    s = re.sub(r"^(x|y|a|n|k)=", "", s)
    s = re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", s)                  # \sqrt2 -> \sqrt{2}
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)           # \frac12 -> \frac{1}{2}
    if re.fullmatch(r"\(([^()]*)\)", s) and "," in s:             # (3,5,7) -> 3,5,7 (ordered tuple kept in order)
        s = s[1:-1]
    return s.lower()


def is_equiv(pred, gold):
    """Answer match: math_verify if installed, else normalised string / numeric equality."""
    if pred is None or gold is None:
        return False
    try:
        from math_verify import parse, verify
        if verify(parse("$" + gold + "$"), parse("$" + pred + "$")):
            return True
    except Exception:
        pass                                                      # a math_verify "no" still gets the string check
    a, b = _norm(pred), _norm(gold)
    if a == b:
        return True
    x, y = _num(a), _num(b)
    return x is not None and y is not None and math.isclose(x, y, rel_tol=1e-9)


def _num(s):
    """A plain number, a/b, or \\frac{a}{b} (optionally negative) as a float; else None."""
    s = s.replace(",", "")
    m = re.fullmatch(r"(-?)\\frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}", s) or re.fullmatch(r"(-?)\(?(-?[\d.]+)\)?/\(?(-?[\d.]+)\)?", s)
    try:
        if m:
            v = float(m.group(2)) / float(m.group(3))
            return -v if m.group(1) else v
        return float(s)
    except (ValueError, ZeroDivisionError):
        return None


def final_answer(text):
    """Answer of a reasoning trace: the last \\boxed{} after </think> if present, else anywhere."""
    if text and "</think>" in text:
        a = last_boxed(text.split("</think>")[-1])
        if a is not None:
            return a
    return last_boxed(text)
