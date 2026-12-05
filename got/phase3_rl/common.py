"""Shared data structures: traces, paragraphs, trees, and the label vocabulary.

A trace is stored as one JSON object per line (jsonl):
  trace_id, source, problem, gold_answer, reasoning, correct,
  token_ids (optional, reasoning tokens as generated), top_logprobs (optional, per token list of floats)

A tree (output of every construction method and of every gold source) is:
  {"trace_id", "method",
   "attempts":   [{"id", "start_p", "end_p", "parent", "status", "retracted_by_p"}],
   "events":     [{"p", "event"}],                       # one per paragraph
   "retractions":[{"verdict_p", "target_attempt"}]}
Paragraph indices (p) refer to split_paragraphs(reasoning).
"""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

# Paragraph events
SETUP, CONTINUE, CREATE, RETRACT, VERIFY, RESUME, ANSWER = (
    "setup", "continue", "create", "retract", "verify", "resume", "answer")
EVENTS = (SETUP, CONTINUE, CREATE, RETRACT, VERIFY, RESUME, ANSWER)

# Attempt statuses
USED, FAILED_REJECTED, FAILED_ABANDONED, VERIFICATION, RESUMED, UNKNOWN = (
    "used", "failed_rejected", "failed_abandoned", "verification", "resumed", "unknown")
STATUSES = (USED, FAILED_REJECTED, FAILED_ABANDONED, VERIFICATION, RESUMED, UNKNOWN)


@dataclass
class Paragraph:
    idx: int
    text: str
    char_start: int
    char_end: int
    tok_start: int = -1
    tok_end: int = -1


@dataclass
class Trace:
    trace_id: str
    source: str
    problem: str
    gold_answer: str
    reasoning: str
    correct: bool | None = None
    token_ids: list | None = None
    top_logprobs: list | None = None
    paragraphs: list = field(default_factory=list)

    def __post_init__(self):
        self.paragraphs = split_paragraphs(self.reasoning)


# ---------------------------------------------------------------- io

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_traces(path):
    keep = {"trace_id", "source", "problem", "gold_answer", "reasoning", "correct", "token_ids", "top_logprobs"}
    return [Trace(**{k: v for k, v in r.items() if k in keep}) for r in read_jsonl(path)]


# ---------------------------------------------------------------- text handling

def extract_reasoning(text):
    """Return the thinking part of a QwQ response: text between <think> and </think> (or all text if no tags)."""
    if "</think>" in text:
        text = text.split("</think>", 1)[0]
    if "<think>" in text:
        text = text.split("<think>", 1)[1]
    return text.lstrip("\n")


def split_paragraphs(reasoning):
    """Split at blank lines, keeping character offsets. Each '\\n\\n' separator belongs to the paragraph before it."""
    paras, pos = [], 0
    for m in re.finditer(r"\n\s*\n", reasoning):
        chunk = reasoning[pos:m.start()]
        if chunk.strip():
            paras.append(Paragraph(len(paras), chunk.strip(), pos, m.end()))
        pos = m.end()
    tail = reasoning[pos:]
    if tail.strip():
        paras.append(Paragraph(len(paras), tail.strip(), pos, len(reasoning)))
    return paras


def build_prompt(tokenizer, problem):
    """Chat prompt ending right where the reasoning starts. '<think>' is added only for models whose chat
    template uses it (QwQ-32B, Qwen3, R1 distills); QwQ-32B-Preview has no think tags."""
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": problem}], tokenize=False, add_generation_prompt=True)
    if "<think>" in (tokenizer.chat_template or "") and not prompt.rstrip().endswith("<think>"):
        prompt += "<think>\n"
    return prompt


def attach_token_spans(trace, tokenizer):
    """Tokenize prompt + reasoning and give every paragraph its [tok_start, tok_end) in the full sequence.

    Returns the full list of input ids. Re-tokenizing text can differ slightly from the tokens the model sampled;
    that is fine for teacher-forced scoring.
    """
    prompt = build_prompt(tokenizer, trace.problem)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    enc = tokenizer(trace.reasoning, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    base = len(prompt_ids)
    j = 0
    for p in trace.paragraphs:
        while j < len(offsets) and offsets[j][1] <= p.char_start:
            j += 1
        start = j
        while j < len(offsets) and offsets[j][0] < p.char_end:
            j += 1
        p.tok_start, p.tok_end = base + start, base + j
    return prompt_ids + enc["input_ids"]


# ---------------------------------------------------------------- answers

_BOXED = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
_ANSWER_IS = re.compile(r"answer\s+(?:is|should be|would be)[:\s]*\$?\s*(-?\d+(?:\.\d+)?)", re.I)
_TRAILING_EQ = re.compile(r"=\s*\$?\s*(-?\d+(?:\.\d+)?)\s*\$?\.?\s*$")


def candidate_answer(text):
    """Explicit candidate answer stated in a paragraph, or None. Checked in order: \\boxed{}, 'answer is X', trailing '= X'."""
    for rx in (_BOXED, _ANSWER_IS):
        hits = rx.findall(text)
        if hits:
            return normalize_answer(hits[-1])
    m = _TRAILING_EQ.search(text.strip())
    return normalize_answer(m.group(1)) if m else None


def normalize_answer(a):
    a = str(a).strip().strip("$").replace(",", "").replace(" ", "")
    a = re.sub(r"^\\text\{(.*)\}$", r"\1", a)
    try:
        f = float(a)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return a


def empty_tree(trace_id, method):
    return {"trace_id": trace_id, "method": method, "attempts": [], "events": [], "retractions": []}
