"""A reasoners LanguageModel served by vLLM's OpenAI-compatible server (continuous batching, automatic prefix caching).

Drop-in for reasoners' HFModel in what RAP uses. Many search processes share one server, so the server batches their
requests continuously and reuses the KV of the shared few-shot prompt and tree prefixes.
  generate               /v1/completions; identical prompts in one call go out as one request with n samples.
                         A string eos (RAP passes '\\n') is a stop string: one sub-question or answer per call, as
                         RAP intends (HFModel's token-id stop fails with Qwen's tokenizer; see _eos).
  get_next_token_logits  log-probabilities of the candidate tokens at the next position (top-20 logprobs of the raw
                         model output, or prompt_logprobs of prompt + candidate if a candidate is not in the top 20).
                         RAP only uses a softmax over the candidates, which is identical for logits and log-probs.
  get_loglikelihood      sum of prompt log-probabilities of the tokens after the prefix.
"""
import time

import numpy as np
import requests
from reasoners import GenerateOutput, LanguageModel


class VLLMLM(LanguageModel):
    def __init__(self, url, model, tokenizer, max_new_tokens=256, timeout=1800):
        self.url = url.rstrip("/") + "/v1/completions"
        self.model, self.tokenizer, self.max_new_tokens, self.timeout = model, tokenizer, max_new_tokens, timeout
        self.s = requests.Session()

    def _post(self, **body):
        for attempt in range(4):                              # connection drops and 5xx: retry; 4xx: raise at once
            try:
                r = self.s.post(self.url, json={"model": self.model, **body}, timeout=self.timeout)
            except requests.ConnectionError:
                if attempt == 3:
                    raise
                time.sleep(5 * 2 ** attempt)
                continue
            if r.status_code == 200:
                return sorted(r.json()["choices"], key=lambda c: c["index"])
            if r.status_code < 500 or attempt == 3:
                raise RuntimeError(f"vLLM {r.status_code}: {r.text[:500]}")
            time.sleep(5 * 2 ** attempt)

    @staticmethod
    def _eos(eos):
        """(stop strings, stop token ids). A string eos stops on the text, not on a token id: HFModel's single id
        works for LLaMA, which always tokenizes '\\n' alone, but Qwen merges it with the punctuation before it
        ('?\\n', '.\\n'), so the id never appears and RAP's one-line steps run on to max_new_tokens."""
        strs, ids = [], []
        for t in eos if isinstance(eos, list) else [] if eos is None else [eos]:
            if isinstance(t, str):
                strs.append(t)
            elif isinstance(t, int):
                ids.append(t)
        return strs, ids

    def generate(self, inputs, max_length=None, max_new_tokens=None, do_sample=False, temperature=1.0, top_k=50,
                 top_p=1.0, num_return_sequences=1, eos_token_id=None, hide_input=True, output_log_probs=False,
                 **kwargs):
        inputs = list(inputs) * num_return_sequences
        stop, stop_ids = self._eos(eos_token_id)
        body = {"max_tokens": max_new_tokens or self.max_new_tokens, "stop": stop, "stop_token_ids": stop_ids,
                "skip_special_tokens": True}
        if not do_sample or temperature == 0:
            body["temperature"] = 0.0                         # greedy, as HFModel
        else:
            body.update(temperature=temperature, top_k=top_k, top_p=top_p)
        texts = [None] * len(inputs)
        groups = {}
        for i, p in enumerate(inputs):
            groups.setdefault(p, []).append(i)
        for p, idx in groups.items():
            if body["temperature"] == 0:                      # greedy samples are identical; some vLLM versions refuse n > 1
                choices = self._post(prompt=p, n=1, **body) * len(idx)
            else:
                choices = self._post(prompt=p, n=len(idx), **body)
            for i, c in zip(idx, choices):
                texts[i] = c["text"] if hide_input else p + c["text"]
        return GenerateOutput(texts, None)

    def _cand_id(self, cand):
        t = self.tokenizer.encode(cand, add_special_tokens=False)
        return t[1] if len(t) > 1 else t[0]                   # HFModel's choice for multi-token candidates

    def _prompt_logprobs(self, ids):
        """Log-probability of each token of `ids` given the tokens before it (first entry None)."""
        plp = self._post(prompt=ids, max_tokens=1, temperature=0.0, prompt_logprobs=0)[0]["prompt_logprobs"]
        return [None if d is None else d[str(t)]["logprob"] for t, d in zip(ids, plp)]

    def get_next_token_logits(self, prompt, candidates, **kwargs):
        prompts = [prompt] if isinstance(prompt, str) else list(prompt)
        if isinstance(candidates[0], str):
            candidates = [candidates] * len(prompts)
        out = []
        for p, cands in zip(prompts, candidates):
            ids = self.tokenizer.encode(p)                    # as HFModel's tokenizer(prompt)
            c = self._post(prompt=ids, max_tokens=1, temperature=0.0, logprobs=20,
                           return_tokens_as_token_ids=True)[0]
            top = {int(k.split(":")[1]): v for k, v in c["logprobs"]["top_logprobs"][0].items()}
            row = []
            for cand in cands:
                t = self._cand_id(cand)
                row.append(top[t] if t in top else self._prompt_logprobs(ids + [t])[-1])
            out.append(np.asarray(row, dtype=np.float32))
        return out

    def get_loglikelihood(self, prefix, contents, **kwargs):
        n = len(self.tokenizer.encode(prefix, add_special_tokens=False))
        return np.asarray([sum(self._prompt_logprobs(self.tokenizer.encode(c, add_special_tokens=False))[n:])
                           for c in contents], dtype=np.float32)
