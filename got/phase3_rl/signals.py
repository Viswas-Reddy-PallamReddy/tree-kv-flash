"""Phase 2: record the generating model's own signals over each trace in one teacher-forced pass (no LLM labeller).

For every unit (a ReasoningFlow node, roughly a sentence; see rf_node_gold.py) it records, using only tokens up to
the end of that unit, so every signal is available online at the moment the unit is finished:
  attn     [L, KV, U+1, U+1]  attention from the unit's tokens onto each earlier unit, averaged over the unit's
                              tokens and over the query heads sharing one KV head. Row/column 0 is the prompt
                              (and any text before the first unit); unit u is row/column u+1.
  h_last, h_mean [len(layers), U+1, hidden]  decoder-layer output at the unit's last token, and its mean over the unit.
  entropy  [T]                full-softmax entropy (nats) of the next-token distribution at every position.
  unit_tok [U+1, 2]           [first, last] token position of each unit (-1 if a unit got no token).

Attention is recomputed inside a forward hook on every attention module, chunk by chunk, from the captured
queries (RoPE applied as in the model) and the keys already in the KV cache. The full T x T matrix is never stored.
Check it once against the model's own eager attention with --verify.

Usage:
  python rf_node_gold.py --folder v0_human_1
  QWQ_MODEL_PATH=Qwen/QwQ-32B-Preview python signals.py --units data/units_rf_v0_human_1.jsonl --verify
  QWQ_MODEL_PATH=Qwen/QwQ-32B-Preview python signals.py --units data/units_rf_v0_human_1.jsonl
  Smaller GPUs: add QWQ_LOAD_4BIT=1 (bitsandbytes), QWQ_DTYPE=float16 on T4, and a smaller --chunk.
Writes: outputs/signals/<units file stem>/<trace_id>.npz
"""
import argparse
import bisect
import importlib
import json
import os

import numpy as np
import torch

import config
from common import build_prompt, read_jsonl


def load_model(attn_impl="sdpa"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(config.MODEL_PATH)
    dm = os.environ.get("QWQ_DEVICE_MAP", "auto")   # e.g. cuda:0 on the Spark: "auto" offloads to disk there
    kw = dict(device_map=dm if dm == "auto" else {"": dm}, attn_implementation=attn_impl)
    dtype = getattr(torch, config.DTYPE)
    if os.environ.get("QWQ_LOAD_4BIT") == "1":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype,
                                                       bnb_4bit_quant_type="nf4")
    try:
        model = AutoModelForCausalLM.from_pretrained(config.MODEL_PATH, dtype=dtype, **kw)
    except TypeError:   # older transformers
        model = AutoModelForCausalLM.from_pretrained(config.MODEL_PATH, torch_dtype=dtype, **kw)
    model.eval()
    return model, tok


def tokenize(tr, tok):
    """Full input ids and, per token, its unit column (0 = prompt or text before the first unit, u+1 = unit u)."""
    prompt_ids = tok(build_prompt(tok, tr["problem"]), add_special_tokens=False)["input_ids"]
    enc = tok(tr["reasoning"], add_special_tokens=False, return_offsets_mapping=True)
    starts = [s for s, _ in tr["units"]]
    cols = [bisect.bisect_right(starts, a) for a, _ in enc["offset_mapping"]]   # = (unit index) + 1, or 0
    return prompt_ids + enc["input_ids"], [0] * len(prompt_ids) + cols


def keys_of(cache, layer):
    if hasattr(cache, "layers"):                  # transformers >= 4.56
        return cache.layers[layer].keys
    return cache.key_cache[layer]


class Recorder:
    """Forward hooks that accumulate per-unit attention mass and hidden states while the trace is prefilled."""

    def __init__(self, model, tok_col, n_cols, h_layers, q_block=512):
        cfg = model.config
        self.model = model
        self.H, self.KV = cfg.num_attention_heads, cfg.num_key_value_heads
        self.D = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.H
        self.G = self.H // self.KV                 # query heads h = g*G .. g*G+G-1 read KV head g (repeat_kv order)
        self.L = cfg.num_hidden_layers
        self.C = n_cols
        self.q_block = q_block
        self.tok_col_cpu = torch.tensor(tok_col)
        self._tok_col = {}
        self.h_layers = list(h_layers)
        self.attn = torch.zeros(self.L, self.KV, self.C, self.C, dtype=torch.float32)
        self.h_sum = {l: torch.zeros(self.C, cfg.hidden_size) for l in self.h_layers}
        self.h_last = {l: torch.zeros(self.C, cfg.hidden_size) for l in self.h_layers}
        last = {}
        for i, c in enumerate(tok_col):
            last[c] = i
        self.last_pos = last                       # unit column -> position of its last token
        self.start = 0
        self.cache = None
        self.q = {}
        self.handles = []
        layers = model.model.layers
        self.rotary = getattr(model.model, "rotary_emb", None) or layers[0].self_attn.rotary_emb   # older versions
        self.rope = importlib.import_module(type(layers[0].self_attn).__module__).apply_rotary_pos_emb
        for l, layer in enumerate(layers):
            att = layer.self_attn
            self.handles.append(att.q_proj.register_forward_hook(self._q_hook(l)))
            self.handles.append(att.register_forward_hook(self._attn_hook(l)))
            if l in self.h_layers:
                self.handles.append(layer.register_forward_hook(self._h_hook(l)))

    def remove(self):
        for h in self.handles:
            h.remove()

    def tok_col(self, device):
        if device not in self._tok_col:
            self._tok_col[device] = self.tok_col_cpu.to(device)
        return self._tok_col[device]

    def _q_hook(self, l):
        def f(mod, inp, out):
            self.q[l] = out.detach()
        return f

    def _attn_hook(self, l):
        def f(mod, inp, out):
            q = self.q.pop(l)[0]                                  # [n, H*D], q_proj output incl. bias
            n, dev = q.shape[0], q.device
            q = q.view(n, self.H, self.D)
            if hasattr(mod, "q_norm"):                            # Qwen3-style norm, applied before RoPE
                q = mod.q_norm(q)
            q = q.transpose(0, 1).unsqueeze(0)                    # [1, H, n, D]
            rdev = self.rotary.inv_freq.device                    # rotary module may sit on another GPU
            pos = torch.arange(self.start, self.start + n, device=rdev).unsqueeze(0)
            cos, sin = self.rotary(q.to(rdev), pos)
            q, _ = self.rope(q, q, cos.to(dev), sin.to(dev))
            q = q[0].float()                                      # [H, n, D]
            K = keys_of(self.cache, l)[0]                         # [KV, Tk, D], already RoPE'd, Tk = start + n
            K = K.to(dev)
            Tk = K.shape[1]
            cols = self.tok_col(dev)
            k_col = cols[:Tk]
            q_col = cols[self.start:self.start + n]
            scale = getattr(mod, "scaling", self.D ** -0.5)
            key_pos = torch.arange(Tk, device=dev)
            acc = torch.zeros(self.KV, self.C, self.C, device=dev)
            for g in range(self.KV):
                Kg = K[g].float()                                 # [Tk, D]
                for b in range(0, n, self.q_block):
                    qs = q[g * self.G:(g + 1) * self.G, b:b + self.q_block]     # [G, nb, D]
                    nb = qs.shape[1]
                    s = torch.einsum("gnd,td->gnt", qs, Kg) * scale
                    qpos = self.start + b + torch.arange(nb, device=dev)
                    s.masked_fill_((key_pos[None, :] > qpos[:, None])[None], float("-inf"))
                    p = s.softmax(-1).mean(0)                     # [nb, Tk], mean over the G query heads
                    mass = torch.zeros(nb, self.C, device=dev).index_add_(1, k_col, p)
                    acc[g].index_add_(0, q_col[b:b + nb], mass)
            self.attn[l] += acc.cpu()
        return f

    def _h_hook(self, l):
        def f(mod, inp, out):
            h = (out[0] if isinstance(out, tuple) else out)[0].float()      # [n, hidden]
            n = h.shape[0]
            cols = self.tok_col(h.device)[self.start:self.start + n]
            self.h_sum[l] += torch.zeros(self.C, h.shape[1], device=h.device).index_add_(0, cols, h).cpu()
            for c, p in self.last_pos.items():
                if self.start <= p < self.start + n:
                    self.h_last[l][c] = h[p - self.start].cpu()
        return f


@torch.no_grad()
def entropy_of(logits, block=1024):
    out = []
    for i in range(0, logits.shape[0], block):
        lp = torch.log_softmax(logits[i:i + block].float(), dim=-1)
        out.append(-(lp.exp() * lp).sum(-1))
    return torch.cat(out).cpu()


@torch.no_grad()
def run_trace(model, ids, tok_col, n_cols, h_layers, chunk, q_block):
    from transformers import DynamicCache
    rec = Recorder(model, tok_col, n_cols, h_layers, q_block)
    rec.cache = DynamicCache()
    dev = model.get_input_embeddings().weight.device
    x = torch.tensor([ids], device=dev)
    ent = []
    try:
        for s in range(0, len(ids), chunk):
            rec.start = s
            out = model(input_ids=x[:, s:s + chunk], past_key_values=rec.cache, use_cache=True)
            ent.append(entropy_of(out.logits[0]))
            del out
    finally:
        rec.remove()
    return rec, torch.cat(ent)


def verify(model, tok, tr, n_tok=192):
    """Compare recomputed attention with the model's own eager attention on the first n_tok tokens."""
    ids, cols = tokenize(tr, tok)
    ids, cols = ids[:n_tok], cols[:n_tok]
    C = max(cols) + 1
    rec, _ = run_trace(model, ids, cols, C, [], chunk=64, q_block=64)   # several chunks, to test chunking too

    def set_impl(name):
        if hasattr(model, "set_attn_implementation"):
            model.set_attn_implementation(name)
        else:                                                    # older transformers
            model.config._attn_implementation = name

    set_impl("eager")
    try:
        dev = model.get_input_embeddings().weight.device
        with torch.no_grad():
            out = model(input_ids=torch.tensor([ids], device=dev), output_attentions=True)
    finally:
        set_impl("sdpa")
    colt = torch.tensor(cols)
    worst = 0.0
    for l in sorted({0, rec.L // 2, rec.L - 1}):
        a = out.attentions[l][0].float().cpu()                         # [H, T, T]
        for g in range(rec.KV):
            p = a[g * rec.G:(g + 1) * rec.G].mean(0)                    # [T, T]
            mass = torch.zeros(len(ids), C).index_add_(1, colt, p)
            ref = torch.zeros(C, C).index_add_(0, colt, mass)
            worst = max(worst, (ref - rec.attn[l, g]).abs().max().item())
    counts = torch.bincount(colt, minlength=C).float()
    row_err = (rec.attn.sum(-1) - counts).abs().max().item()
    print(f"verify: max |recomputed - eager| = {worst:.4g} (summed over a unit's tokens); "
          f"max row-sum error = {row_err:.3g}. Expect both near 0 (bf16 noise up to ~1e-2).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", required=True, help="output of rf_node_gold.py")
    ap.add_argument("--h-layers", type=int, nargs="*", default=None,
                    help="decoder layers whose output is kept (default: every 8th, plus M5_LAYER and the last)")
    ap.add_argument("--chunk", type=int, default=2048, help="prefill chunk; lower it if memory runs out")
    ap.add_argument("--q-block", type=int, default=512, help="queries per attention block inside a chunk")
    ap.add_argument("--max-tokens", type=int, default=32768, help="skip longer traces")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--verify", action="store_true", help="only check the attention recomputation, then exit")
    args = ap.parse_args()

    traces = read_jsonl(args.units)
    if args.limit:
        traces = traces[:args.limit]
    model, tok = load_model()
    if args.verify:
        verify(model, tok, traces[0])
        return
    L = model.config.num_hidden_layers
    h_layers = args.h_layers if args.h_layers is not None else sorted(
        {*range(7, L, 8), min(config.M5_LAYER, L - 1), L - 1})
    out_dir = config.OUT_DIR / "signals" / os.path.splitext(os.path.basename(args.units))[0]
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"model": config.MODEL_PATH, "dtype": config.DTYPE, "4bit": os.environ.get("QWQ_LOAD_4BIT") == "1",
            "h_layers": h_layers, "traces": {}}
    if (out_dir / "meta.json").exists():              # resume: keep entries written by earlier runs
        meta["traces"] = json.loads((out_dir / "meta.json").read_text(encoding="utf-8")).get("traces", {})
    for i, tr in enumerate(traces):
        path = out_dir / f"{tr['trace_id']}.npz"
        if path.exists():
            continue
        ids, cols = tokenize(tr, tok)
        if len(ids) > args.max_tokens:
            meta["traces"][tr["trace_id"]] = "skipped: too long"
            continue
        C = len(tr["units"]) + 1
        rec, ent = run_trace(model, ids, cols, C, h_layers, args.chunk, args.q_block)
        counts = torch.bincount(torch.tensor(cols), minlength=C).float()
        unit_tok = np.full((C, 2), -1, dtype=np.int64)
        for p, c in enumerate(cols):
            if unit_tok[c, 0] < 0:
                unit_tok[c, 0] = p
            unit_tok[c, 1] = p
        np.savez_compressed(
            path,
            attn=(rec.attn / counts.clamp(min=1)[None, None, :, None]).half().numpy(),
            counts=counts.numpy(), entropy=ent.half().numpy(), unit_tok=unit_tok,
            h_last=torch.stack([rec.h_last[l] for l in h_layers]).half().numpy() if h_layers else np.zeros(0),
            h_mean=torch.stack([rec.h_sum[l] / counts.clamp(min=1)[:, None] for l in h_layers]).half().numpy()
            if h_layers else np.zeros(0))
        meta["traces"][tr["trace_id"]] = {"tokens": len(ids), "units": C - 1}
        print(f"[{i + 1}/{len(traces)}] {tr['trace_id']}: {len(ids)} tokens, {C - 1} units -> {path.name}", flush=True)
        del rec
        torch.cuda.empty_cache()
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
