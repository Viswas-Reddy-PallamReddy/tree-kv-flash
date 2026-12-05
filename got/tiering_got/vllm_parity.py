"""Checks that the vLLM backend gives what reasoners' HFModel gives on RAP's own prompts (run once before G1).

  1. Yes/No usefulness probability (RAP's fast reward) on RAP's useful-question prompt: |HF - vLLM| per prompt
  2. Greedy sub-question generation on RAP's decomposition prompt, '\\n' as eos: identical, or the common prefix
HF runs in fp16 here (HFModel's get_next_token_logits calls .numpy(), which bf16 tensors do not support) and vLLM in
bf16, so differences up to ~0.03 and late greedy divergence are expected; large ones mean the backend is wrong.

Usage: python vllm_parity.py --repo ~/amcas_data/raw/llm-reasoners --model Qwen/Qwen2.5-7B-Instruct
Needs the vLLM server running and ~16 GB free memory for the HF copy of the model.
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

QUESTIONS = [
    ("Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
     "How many clips did Natalia sell altogether in April and May?", "How many clips did Natalia sell in May?"),
    ("Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. "
     "How much did she earn?", "What color is Weng's shirt?"),
    ("A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?",
     "How many bolts of white fiber does it take?"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(Path.home() / "amcas_data" / "raw" / "llm-reasoners"))
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--server", default="http://localhost:8000")
    args = ap.parse_args()
    repo = Path(args.repo).expanduser().resolve()
    sys.path[:0] = [str(HERE.parent / "lifecycle"), str(repo)]
    ex = repo / "examples" / "RAP" / "gsm8k"
    useful = json.load(open(ex / "prompts" / "useful_examples.json"))
    pool = json.load(open(ex / "prompts" / "prompt_pool.json"))

    import numpy as np
    import torch
    from transformers import AutoTokenizer
    import reasoners.lm.hf_model as hf_model
    from vllm_lm import VLLMLM
    orig = hf_model.AutoModelForCausalLM.from_pretrained
    hf_model.AutoModelForCausalLM.from_pretrained = lambda *a, **k: orig(*a, **{"torch_dtype": torch.float16, **k})
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)   # Kimi: custom tiktoken tokenizer
    hf = hf_model.HFModel(args.model, args.model, max_batch_size=4, max_new_tokens=64)
    hf.tokenizer.pad_token_id = hf.model.config.pad_token_id = (
        tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    vl = VLLMLM(args.server, args.model, tok, max_new_tokens=64)

    def p_yes(x):
        x = np.asarray(x, dtype=np.float64)
        e = np.exp(x - x.max())
        return (e / e.sum())[0]

    worst = 0.0
    for q, sub in QUESTIONS:
        p = (useful["input"] + useful["question_prefix"] + q + "\n"
             + useful["new_subquestion_prefix"].format(1) + " " + sub + "\n" + useful["useful_prefix"])
        a = p_yes(hf.get_next_token_logits(p, ["Yes", "No"])[0])
        b = p_yes(vl.get_next_token_logits(p, ["Yes", "No"])[0])
        worst = max(worst, abs(a - b))
        print(f"P(useful)  HF {a:.4f}  vLLM {b:.4f}  diff {abs(a - b):.4f}   [{sub}]")
    print(f"max |diff| {worst:.4f} -> {'OK' if worst < 0.03 else 'CHECK'}")

    shots = pool["instruction"] + "\n\n" + "".join(e.format(idx=i + 1) + "\n\n"
                                                   for i, e in enumerate(pool["interactive_examples"][:4]))
    kw = dict(do_sample=False, temperature=0, eos_token_id="\n", max_new_tokens=64, hide_input=True)
    for q, _ in QUESTIONS:
        p = (shots + pool["question_prefix"].format(idx=5, question=q) + "\n"
             + pool["subquestion_prefix"].format(idx=5, sub_idx=1))
        # HFModel's token-id stop does not fire with Qwen (see vllm_lm._eos), so compare HF's first line
        a = hf.generate([p], **kw).text[0].strip().split("\n")[0].strip()
        b = vl.generate([p], **kw).text[0].strip()
        same = "identical" if a == b else f"common prefix {len(os.path.commonprefix([a, b]))}/{len(a)} chars"
        print(f"greedy {same}: HF {a[:80]!r} | vLLM {b[:80]!r}")


if __name__ == "__main__":
    main()
