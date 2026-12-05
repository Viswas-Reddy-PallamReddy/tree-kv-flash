"""Correctness checks for am_span.py before any fidelity number is trusted (Phase 0 of the compaction plan).

Default model: Qwen/Qwen2.5-0.5B-Instruct in float32 (same Qwen2 architecture as QwQ-32B-Preview), so the checks are
exact and fast. `--model config` runs them on the model in config.py / QWQ_* env vars (4-bit on Kaggle: looser).
Every check compares next-token distributions over a teacher-forced continuation (max per-token KL, nats):
  1 bias path      am_sdpa override, nothing edited                      == stock transformers
  2 keep-all       span replaced by its own keys/values, beta = 0         == stock
  3 beta           span keys duplicated (beta 0)  == span once with beta = log 2
  4 AM exact       Attention Matching with m = n on the span's queries    == stock (beta ~ 0, values ~ original)
  5 positions      RoPE shift +d then -d is the identity; reindex with m = n == stock; every cached key rotated by -d
                   with the continuation started d positions earlier == stock (catches a sign or offset error in Rope)
  6 sanity         oracle-fit AM at 4x is closer to stock than dropping the span (informational, not a pass/fail)
  7 info           drop-with-gap vs text-deletion + re-prefill (how much the position gap itself matters)
Usage: python selftest_am.py --am-repo am_repo [--model config] [--units data/units_rf_v0_human_1.jsonl]
"""
import argparse
import math
import os
import sys

import torch

from am_span import (QCapture, Rope, extend, fit_span, install_attention, load_am, make_algorithm, prefill, reindex,
                     splice)

TEXT = ("Let us compute the sum of the first hundred odd numbers. The first odd number is 1 and the hundredth is 199. "
        "Pairing the first with the last gives 200, and there are fifty such pairs, so the sum is 10000. Wait, that "
        "is not right: fifty pairs of 200 is 10000, which agrees with the formula n squared for n equal to 100. ") * 8


def load(name, dtype):
    if name == "config":
        from signals import load_model
        return load_model()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=getattr(torch, dtype), attn_implementation="sdpa")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=getattr(torch, dtype), attn_implementation="sdpa")
    return model.to(dev).eval(), tok


@torch.no_grad()
def stock(model, ids, n_prefix, chunk):
    """Unmodified transformers forward (am_sdpa passthrough): log-probs at positions n_prefix .. end."""
    from transformers import DynamicCache
    dev = model.get_input_embeddings().weight.device
    x = torch.tensor([ids], device=dev)
    cache, out = DynamicCache(), []
    for s in range(0, len(ids), chunk):
        lp = model(input_ids=x[:, s:s + chunk], past_key_values=cache, use_cache=True).logits[0].float().log_softmax(-1)
        out.append(lp)
    return torch.cat(out)[n_prefix:]


def max_kl(ref, lp):
    return float((ref.exp() * (ref - lp)).sum(-1).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--am-repo", default="am_repo")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct", help="'config' = the model from config.py")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--units", default=None, help="take the text of the first trace from this file")
    ap.add_argument("--chunk", type=int, default=128)
    args = ap.parse_args()

    load_am(os.path.abspath(args.am_repo))
    install_attention()
    model, tok = load(args.model, args.dtype)
    exact = args.model != "config" and args.dtype == "float32"
    tol = 1e-4 if exact else 2e-2
    rope = Rope(model)
    L = model.config.num_hidden_layers
    if args.units:
        from common import read_jsonl
        ids = tok(read_jsonl(args.units)[0]["reasoning"], add_special_tokens=False)["input_ids"]
    else:
        ids = tok(TEXT, add_special_tokens=False)["input_ids"]
    ids = ids[:600]
    P, C = ids[:400], ids[400:560]
    s0, s1 = 150, 300
    n = s1 - s0
    print(f"model {args.model} ({args.dtype}), {len(P)} prefix + {len(C)} continuation tokens, span [{s0}, {s1}), "
          f"tolerance {tol:g} nats")

    ref = stock(model, P + C, len(P), args.chunk)
    run = lambda kv, bias, pos0=len(P): torch.cat(list(extend(model, kv, bias, C, pos0, args.chunk)))
    cap = QCapture(model, s0, len(P))
    try:
        kv = prefill(model, P, args.chunk, cap)
    finally:
        cap.remove()
    results = {}

    results["1 bias path == stock"] = max_kl(ref, run(kv, None))

    keep = [(K[0, :, s0:s1], torch.zeros(K.shape[1], n, device=K.device), V[0, :, s0:s1]) for K, V in kv]
    results["2 keep-all splice == stock"] = max_kl(ref, run(*splice(kv, s0, s1, keep)))

    dup = [(torch.cat([k, k], 1), torch.zeros(k.shape[0], 2 * n, device=k.device), torch.cat([v, v], 1))
           for k, _, v in keep]
    once = [(k, torch.full((k.shape[0], n), math.log(2), device=k.device), v) for k, _, v in keep]
    results["3 duplicated keys == beta log 2"] = max_kl(run(*splice(kv, s0, s1, dup)), run(*splice(kv, s0, s1, once)))

    algo = make_algorithm("hak")

    def fitq(l):
        q, p = cap.get(l)
        return rope(q, p, kv[l][0].device)

    am_full = [fit_span(K, V, fitq(l), s0, s1, n, "hak", algo) for l, (K, V) in enumerate(kv)]
    bmax = max(float(b.abs().max()) for _, b, _, _ in am_full)
    results["4 AM with m = n == stock"] = max_kl(ref, run(*splice(kv, s0, s1, am_full)))

    K0 = kv[L // 2][0][0]
    pos = torch.arange(K0.shape[1], device=K0.device)
    rt = rope(rope(K0, pos * 0 + 37, K0.device), pos * 0 - 37, K0.device)
    rot_err = float((rt - K0.float()).abs().max() / K0.float().abs().max())
    ident = [(k, b, v, torch.arange(n, device=k.device)[None].expand(k.shape[0], -1)) for k, b, v in keep]
    results["5 reindex with m = n == stock"] = max_kl(ref, run(*reindex(kv, s0, s1, ident, rope), pos0=len(P)))
    d = 37                                                # RoPE is relative: shift every key and the queries alike
    shifted = [(rope(K[0], torch.full((K.shape[2],), -d, device=K.device), K.device)[None].to(K.dtype), V)
               for K, V in kv]
    results["5 all keys and continuation shifted by -37 == stock"] = max_kl(ref, run(shifted, None, pos0=len(P) - d))

    capo = QCapture(model, len(P), len(P) + len(C))
    try:
        for _ in extend(model, kv, None, C, len(P), args.chunk, capo):
            pass
    finally:
        capo.remove()
    m4 = math.ceil(n / 4)
    am4 = [fit_span(K, V, rope(*capo.get(l), K.device), s0, s1, m4, "hak", algo) for l, (K, V) in enumerate(kv)]
    mean_kl = lambda lp: float((ref.exp() * (ref - lp)).sum(-1).mean())
    drop_kl = mean_kl(run(*splice(kv, s0, s1, [(None, None, None)] * L)))
    am4_kl = mean_kl(run(*splice(kv, s0, s1, am4)))
    P2 = P[:s0] + P[s1:]
    td_kl = mean_kl(torch.cat(list(extend(model, prefill(model, P2, args.chunk), None, C, len(P2), args.chunk))))

    ok = True
    for k, v in results.items():
        status = "PASS" if v <= (10 * tol if k.startswith("4") else tol) else "FAIL"   # 4 goes through a lstsq refit
        ok &= status == "PASS"
        print(f"  [{status}] {k}: max KL {v:.2e}")
    status = "PASS" if rot_err < (1e-5 if exact else 1e-2) else "FAIL"
    ok &= status == "PASS"
    print(f"  [{status}] 5 RoPE shift +37 then -37: max relative error {rot_err:.2e}")
    print(f"  [info] 4 max |beta| with m = n: {bmax:.3f} (expect ~0)")
    print(f"  [{'ok' if am4_kl < drop_kl else 'CHECK'}] 6 mean KL: AM-oracle 4x {am4_kl:.4f} vs drop {drop_kl:.4f}")
    print(f"  [info] 7 mean KL: drop with gap {drop_kl:.4f} vs text deletion + re-prefill {td_kl:.4f}")
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED: do not run fidelity.py; send this output")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
