"""Process reward model (Qwen/Qwen2.5-Math-PRM-7B) served by vLLM as a pooling model: step scores for partial solutions.

Input as on the model card and in search-and-learn's Qwen_2_5_Math PRM: chat template with the system prompt
"Please reason step by step, and put your final answer within \\boxed{}.", the question as the user turn, and the
solution as the assistant turn with "<extra_0>" after every step (steps are separated by blank lines). The step
score is the probability of the positive class at each "<extra_0>" token (softmax over the 2-label head).
Request: POST /pooling {"model", "input": [texts], "task": "token_classify"}; vLLM returns per-token class
probabilities, or per-step ones if the server uses STEP pooling; both are handled. The tokenizer here is the PRM's own
(a Qwen2 tokenizer; loads with the client venv's transformers), used only to find the "<extra_0>" positions.

Check against the model card (expected step scores [1.0, 0.19, 0.98, 1.0]: step 2 contains the error):
  python vllm_prm.py --server http://localhost:8001 [--model Qwen/Qwen2.5-Math-PRM-7B]
"""
import argparse
import sys
import time

import numpy as np
import requests

SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."
SEP = "<extra_0>"


def post(url, body, tries=4):
    """POST with retries on connection errors and 5xx; 4xx raises at once (a bad request does not get better)."""
    for k in range(tries):
        try:
            r = requests.post(url, json=body, timeout=1800)
            if r.status_code < 500:
                if r.status_code >= 400:
                    raise requests.HTTPError(f"{r.status_code}: {r.text[:500]}", response=r)
                return r.json()
            err = f"{r.status_code}: {r.text[:300]}"
        except requests.ConnectionError as e:
            err = str(e)
        if k == tries - 1:
            raise RuntimeError(f"{url} failed {tries} times: {err}")
        time.sleep(5 * 2 ** k)


def steps_of(solution):
    return [s.strip() for s in solution.split("\n\n") if s.strip()]


class PRM:
    def __init__(self, server, model="Qwen/Qwen2.5-Math-PRM-7B"):
        from transformers import AutoTokenizer
        self.url, self.model = server.rstrip("/"), model
        self.tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        self.sep_id = self.tok.convert_tokens_to_ids(SEP)
        self.task = "token_classify"                     # dropped after the first 400 if this vLLM does not take it

    def render(self, question, solution):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question},
                {"role": "assistant", "content": SEP.join(steps_of(solution)) + SEP}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)

    def _pool(self, texts):
        body = {"model": self.model, "input": texts}
        if self.task:
            body["task"] = self.task
        try:
            return post(self.url + "/pooling", body)["data"]
        except requests.HTTPError as e:
            if self.task and e.response is not None and e.response.status_code == 400:
                print(f"PRM server refused task={self.task!r} ({str(e)[:120]}); retrying without it", flush=True)
                self.task = None
                return self._pool(texts)
            raise

    def scores(self, texts):
        """Rendered texts -> list of per-step positive-class probabilities."""
        out = []
        for text, row in zip(texts, sorted(self._pool(texts), key=lambda d: d.get("index", 0))):
            ids = self.tok(text)["input_ids"]
            pos = [i for i, t in enumerate(ids) if t == self.sep_id]
            a = np.asarray(row["data"], dtype=np.float64)
            if a.ndim == 1:                              # flat list of class pairs
                a = a.reshape(-1, 2)
            if len(a) == len(ids):
                a = a[pos]
            elif len(a) != len(pos):
                raise ValueError(f"PRM returned {len(a)} rows for {len(ids)} tokens / {len(pos)} steps")
            if not (np.all(a >= 0) and np.allclose(a.sum(1), 1, atol=1e-2)):   # logits, not probabilities
                a = np.exp(a - a.max(1, keepdims=True))
                a /= a.sum(1, keepdims=True)
            out.append([round(float(x), 6) for x in a[:, 1]])
        return out


CARD = {
    "query": "Sue lives in a fun neighborhood.  One weekend, the neighbors decided to play a prank on Sue.  On Friday morning, the neighbors placed 18 pink plastic flamingos out on Sue's front yard.  On Saturday morning, the neighbors took back one third of the flamingos, painted them white, and put these newly painted white flamingos back out on Sue's front yard.  Then, on Sunday morning, they added another 18 pink plastic flamingos to the collection. At noon on Sunday, how many more pink plastic flamingos were out than white plastic flamingos?",
    "response": [
        "To find out how many more pink plastic flamingos were out than white plastic flamingos at noon on Sunday, we can break down the problem into steps. First, on Friday, the neighbors start with 18 pink plastic flamingos.",
        "On Saturday, they take back one third of the flamingos. Since there were 18 flamingos, (1/3 \\times 18 = 6) flamingos are taken back. So, they have (18 - 6 = 12) flamingos left in their possession. Then, they paint these 6 flamingos white and put them back out on Sue's front yard. Now, Sue has the original 12 pink flamingos plus the 6 new white ones. Thus, by the end of Saturday, Sue has (12 + 6 = 18) pink flamingos and 6 white flamingos.",
        "On Sunday, the neighbors add another 18 pink plastic flamingos to Sue's front yard. By the end of Sunday morning, Sue has (18 + 18 = 36) pink flamingos and still 6 white flamingos.",
        "To find the difference, subtract the number of white flamingos from the number of pink flamingos: (36 - 6 = 30). Therefore, at noon on Sunday, there were 30 more pink plastic flamingos out than white plastic flamingos. The answer is (\\boxed{30})."],
    "expected": [1.0, 0.1904296875, 0.9765625, 1.0],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://localhost:8001")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Math-PRM-7B")
    args = ap.parse_args()
    prm = PRM(args.server, args.model)
    text = prm.render(CARD["query"], "\n\n".join(CARD["response"]))
    got = prm.scores([text])[0]
    ok = len(got) == 4 and max(abs(g - e) for g, e in zip(got, CARD["expected"])) < 0.1
    print(f"PRM step scores {got} (model card: {CARD['expected']}; task={prm.task})")
    print("PRM CHECK: " + ("OK" if ok else "FAIL (scores do not match the model card; do not run the search)"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
