"""Does vLLM tokenize this model the way Hugging Face does? Run before any GPU run with a new model.

Why: on 19 Nov 2026, vLLM 0.32 + transformers 5.19 loaded DeepSeek-R1-Distill-Llama-8B's `LlamaTokenizerFast` config
as a Llama-2-style Metaspace tokenizer: "Hello world" -> ['H', 'elloworld'] instead of ['Hello', 'Ġworld']. Every
prompt of that run reached the model as wrong token ids, and the run had to be redone.

Fix when it fails: save the HF tokenizer to a folder (--save DIR, which also copies the model's config.json) and
start the server with that folder as its tokenizer (serve_vllm.sh: TOKENIZER=DIR).

Usage (with vLLM's python):  python e0_tokenizer_check.py --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B [--tokenizer DIR]
                             python e0_tokenizer_check.py --model ... --save ~/tok_r1llama
Exit code 0 = identical token ids, 1 = mismatch.
"""
import argparse
import json
import os
import shutil
import sys

TEXTS = ["Hello world, it is 5.", "Say hello world twice.\n\nThen compute $\\frac{3}{4} + 2^{10}$ and box it.",
         "Denali’s dogs: 16 + x, Nate’s: 12 - x."]


def vllm_tokenizer(name):
    try:
        from vllm.tokenizers import get_tokenizer
    except ImportError:
        from vllm.transformers_utils.tokenizer import get_tokenizer
    return get_tokenizer(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default=None, help="folder vLLM will be given with --tokenizer (default: the model)")
    ap.add_argument("--save", default=None, help="write the HF tokenizer (+ the model's config.json) to this folder")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    hf = AutoTokenizer.from_pretrained(a.model)
    if a.save:
        from huggingface_hub import hf_hub_download
        d = os.path.expanduser(a.save)
        hf.save_pretrained(d)
        shutil.copy(hf_hub_download(a.model, "config.json"), d)
        print("saved", d, sorted(os.listdir(d)))
        a.tokenizer = d
    vt = vllm_tokenizer(a.tokenizer or a.model)
    ok = True
    for t in TEXTS:
        h, v = hf.encode(t, add_special_tokens=False), vt.encode(t, add_special_tokens=False)
        same = h == v and vt.decode(v) == t
        ok &= same
        print(("ok  " if same else "BAD ") + json.dumps(t)[:50])
        if not same:
            print("   hf  ", hf.convert_ids_to_tokens(h)[:12])
            print("   vllm", vt.convert_ids_to_tokens(v)[:12], repr(vt.decode(v))[:60])
    msgs = [{"role": "user", "content": TEXTS[1]}]
    ch = hf.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    cv = vt.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ok &= ch == cv
    print(("ok  " if ch == cv else "BAD ") + "chat template", repr(cv)[:100])
    print("vllm tokenizer class:", type(vt).__name__, "->", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
