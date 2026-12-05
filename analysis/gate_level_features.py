"""From per-level to per-node-within-level prediction ("which branches at this level are plausible").

The gate in keep_learn / tiered already scores single nodes, but each node is scored in isolation. A MoE router
scores experts RELATIVE to the other experts of the same layer (softmax). Here every node also gets features that
place it among the nodes of its own level (and among its siblings), all observable by the serving engine:
  lv_width      live nodes at this level of the tree
  lv_rank_hits  rank by hit count within the level (0 = most used), normalised by width
  lv_share      this node's share of the level's hits
  lv_rank_rec   rank by recency within the level (0 = most recent), normalised
  sib_rank      rank by hit count among its siblings, normalised
  on_last       node was on the previous request's path
  lv_idle       requests since ANY node of this level was used
Reference (not framework-agnostic): the search's own per-node scores N (visits), Q (mean value), PRM value.
Gates (trained on the five Llama-3B runs only, as before):
  agn           the current engine-only features
  level         agn + within-level features                       (engine-only)
  aware         agn + N, Q, PRM value                             (needs the search framework)
  level+aware   both
Reported: AUC of 'reused within 8 requests' on unseen runs, and the gate_three_tier.py outcome with the learned keep:
hit rate, recompute with drop-all, and SSD writes / recompute with admission ever>=0.2.
Usage (from analysis/): ~/pkvenv/bin/python gate_level_features.py
"""
import json
import sys
from collections import defaultdict

import numpy as np

import features_engine_only as AG
import gate_three_tier as T
from admission_buffer_sim import E6

BASE_AGN = list(AG.AGN)
LEVEL = ["lv_width", "lv_rank_hits", "lv_share", "lv_rank_rec", "sib_rank", "on_last", "lv_idle"]
MODES = ["agn", "level", "aware", "level+aware"]
TESTS = ["L8B MCTS", "gemma MCTS", "gemma-12B MCTS", "L8B best-first", "L8B beam", "L3B MCTS"]
_Orig = AG.Tracker


class Tracker2(_Orig):
    MODE = "agn"

    def __init__(self, t):
        super().__init__(t)
        self._ls_i, self._ls = None, {}

    def _level_stats(self, i):
        if self._ls_i == i:
            return self._ls
        depth = self.t["depth"]
        lv, sibs = defaultdict(list), defaultdict(list)
        for n in self.alive:
            lv[depth[n]].append(n)
            sibs[self.t["parent"][n]].append(n)
        out = {}
        for d, ns in lv.items():
            w = len(ns)
            tot = sum(self.hits[n] for n in ns) or 1
            by_hits = {n: r for r, n in enumerate(sorted(ns, key=lambda n: -self.hits[n]))}
            by_rec = {n: r for r, n in enumerate(sorted(ns, key=lambda n: -self.last.get(n, -1)))}
            idle = i - max(self.last.get(n, -BIG) for n in ns)
            for n in ns:
                out[n] = [w, by_hits[n] / w, self.hits[n] / tot, by_rec[n] / w, 0.0,
                          float(n in self.prev_path), min(idle, 10 ** 6)]
        for p, ns in sibs.items():
            if len(ns) > 1:
                for r, n in enumerate(sorted(ns, key=lambda n: -self.hits[n])):
                    out[n][4] = r / (len(ns) - 1)
        self._ls_i, self._ls = i, out
        return out

    def feats(self, n, i, aware=False):
        m = self.MODE
        f = super().feats(n, i, aware=m in ("aware", "level+aware"))
        if m in ("level", "level+aware"):
            f = f + self._level_stats(i).get(n, [0, 1, 0, 1, 0, 0, 10 ** 6])
        return f


BIG = 10 ** 9
AG.Tracker = Tracker2                          # agnostic.samples / tiered.run build trackers through this name


def set_mode(m):
    Tracker2.MODE = m
    names = list(BASE_AGN)
    if m in ("aware", "level+aware"):
        names += AG.AWARE
    if m in ("level", "level+aware"):
        names += LEVEL
    AG.AGN[:] = names                          # LSim.feat falls back to zeros of this length


def main():
    sys.stdout.reconfigure(line_buffering=True)
    res = []
    for m in MODES:
        set_mode(m)
        print(f"\n######## gate = {m}  ({len(AG.AGN)} features)")
        soon, ever = T.train()
        for lab in TESTS:
            run_dir = T.M.RUNS[lab][0]
            if not (E6 / run_dir / "events.jsonl").exists():
                continue
            _, trees = AG.load(run_dir)
            X, y, _, ev = AG.samples(trees, T.W, every=2)
            auc_s = AG.bauc(y, soon.predict_proba(X)[:, 1])
            auc_e = AG.bauc(ev, ever.predict_proba(X)[:, 1])
            C = T.CAPS[lab]
            r = T.run(lab, C, "learned", soon, ever, ["none", "ever>=0.2", "need"])
            R0, R2, RN = r["rules"]["none"], r["rules"]["ever>=0.2"], r["rules"]["need"]
            print(f"   {lab:16s} C={C:4g} | AUC soon {auc_s:.3f} ever {auc_e:.3f} | hit {r['hit']:5.1%} | "
                  f"drop-all recompute {R0['rc_GB']:6.1f} GB | ever>=0.2: SSD write {R2['W_GB']:6.1f} GB, "
                  f"recompute {R2['rc_GB']:5.1f} GB | oracle admit: SSD write {RN['W_GB']:6.1f} GB"
                  + (f"  (overflow {r['overflow']})" if r["overflow"] else ""))
            res.append({"gate": m, "run": lab, "C": C, "auc_soon": auc_s, "auc_ever": auc_e, "hit": r["hit"],
                        "drop_rc_GB": R0["rc_GB"], "W02_GB": R2["W_GB"], "rc02_GB": R2["rc_GB"],
                        "need_W_GB": RN["W_GB"]})
    (E6 / "node_level.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"\n-> {E6 / 'node_level.json'}")


if __name__ == "__main__":
    main()
