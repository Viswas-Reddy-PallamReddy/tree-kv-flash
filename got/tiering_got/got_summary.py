import glob, json, os, sys
suffix = sys.argv[1] if len(sys.argv) > 1 else "sort32_r2"
print(f"{'run':22} {'probs':>5} {'solved':>6} {'fail':>4} {'accuracy':>8} {'calls/prob':>10} {'prompts/call':>12}")
for m in ("io", "cot", "tot", "tot2", "got"):
    run = os.path.expanduser(f"~/amcas_data/runs/{m}_{suffix}")
    n = s = f = calls = prompts = 0
    for p in glob.glob(run + "/shard_*/got.jsonl"):
        for line in open(p):
            try: r = json.loads(line)
            except json.JSONDecodeError: continue
            if r["type"] == "tree": n += 1; s += bool(r.get("solved"))
            elif r["type"] == "fail": f += 1
    for p in glob.glob(run + "/shard_*/calls.jsonl"):
        for line in open(p):
            try: r = json.loads(line)
            except json.JSONDecodeError: continue
            calls += 1; prompts += len(r["prompts"])
    print(f"{m + '_' + suffix:22} {n:5} {s:6} {f:4} {(s / n if n else 0):8.1%} {(calls / n if n else 0):10.1f} {(prompts / calls if calls else 0):12.1f}")
