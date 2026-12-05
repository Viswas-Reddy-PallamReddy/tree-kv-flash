"""RQ2 (laptop): when does a KV byte earn a flash write? Break-even rules from MEASURED E1 physics.

Inputs: one or more E1 jsons (e1_reload_vs_recompute.py; recompute = prefill of L new tokens after a cached prefix P, and
O_DIRECT reload of the same bytes from NVMe), optionally an RQ1 spans csv (census_prefix_replay.py --out ..._spans.csv).

Outputs (every number labelled measured / assumed):
 1. speed: per (P, L) recompute vs reload (contiguous QD1, QDn, and paged = the smallest chunk at QDn, the realistic
    block-granular tier); reload speed-up; L*(P) = smallest measured L where paged reload beats recompute.
 2. wear vs hold (a write-endurance five-minute rule): T*_wear = wear cost of writing a byte / cost of holding that
    byte in memory per second. Holding beyond T*_wear costs more than writing it once. Prices are CLI args (assumed).
 3. wear vs recompute: p* = wear cost per written token / value of the GPU time a reload saves per token. A paused
    span is worth writing only if its chance of coming back exceeds p*. Device rent is a CLI arg (assumed).
 4. budgeted admission (price-free): with a drive-writes-per-day budget (--dwpd x --drive-tb), which evicted spans
    from RQ1 should be written? Oracle (knows which come back) vs write-on-evict (first come, first written) vs
    write-all; reported as recompute seconds saved and bytes written per day of run time.

Usage: python breakeven_reload_vs_recompute.py runs/e1/<model>_<host>.json [...] [--spans runs/rq1_xxx_spans.csv]
       [--drive-usd 150 --drive-tbw 1200 --drive-tb 2] [--mem-usd-per-gb 10 --mem-years 4]
       [--dev-usd 4000 --dev-years 3] [--dwpd 0.3,1,3]
"""
import argparse
import csv
import json
from pathlib import Path

YEAR = 3.156e7


def paged_key(r):
    ks = [k for k in r if k.startswith("ssd_paged") and k.endswith(f"_qd{THREADS}")]
    if not ks:
        return None
    return min(ks, key=lambda k: int(k[len("ssd_paged"):].split("k_")[0]))


def per_token(d):
    """P -> (recompute ms/token, paged reload ms/token) at the largest measured L (both measured)."""
    out = {}
    for r in d["rows"]:
        k = paged_key(r)
        rl = r[k] if k else r.get(f"ssd_read_ms_x{THREADS}", r["ssd_read_ms_qd1"])
        cur = out.get(r["prefix"])
        if cur is None or r["new"] > cur[2]:
            out[r["prefix"]] = (r["recompute_ms"] / r["new"], rl / r["new"], r["new"])
    return {p: v[:2] for p, v in sorted(out.items())}


def nearest(table, depth):
    ps = [p for p in table if p <= depth] or [min(table)]
    return table[max(ps)]


def main():
    global THREADS
    ap = argparse.ArgumentParser()
    ap.add_argument("e1", nargs="+")
    ap.add_argument("--spans", default=None)
    ap.add_argument("--drive-usd", type=float, default=150.0)
    ap.add_argument("--drive-tbw", type=float, default=1200.0, help="rated TB written (consumer 2 TB TLC ~1,200)")
    ap.add_argument("--drive-tb", type=float, default=2.0)
    ap.add_argument("--mem-usd-per-gb", type=float, default=10.0)
    ap.add_argument("--mem-years", type=float, default=4.0)
    ap.add_argument("--dev-usd", type=float, default=4000.0, help="GPU device price (Spark ~4000; 3090 ~1500)")
    ap.add_argument("--dev-years", type=float, default=3.0)
    ap.add_argument("--dwpd", default="0.3,1,3")
    ap.add_argument("--out")
    a = ap.parse_args()
    wear = a.drive_usd / (a.drive_tbw * 1e12)                       # $/B written       (assumed prices)
    hold = a.mem_usd_per_gb / 1e9 / (a.mem_years * YEAR)             # $/B/s held        (assumed prices)
    dev_s = a.dev_usd / (a.dev_years * YEAR)                          # $/s of device time (assumed prices)
    print(f"assumed prices: wear {wear:.2e} $/B written; memory hold {hold:.2e} $/B/s; device {dev_s * 3600:.3f} $/h")
    print(f"write-endurance five-minute rule (bytes, model-independent): T*_wear = {wear / hold:.0f} s "
          f"= {wear / hold / 60:.1f} min  [assumed prices]")
    res = {"assumed": vars(a), "T_wear_s": wear / hold, "models": {}}
    tables = {}
    for p in a.e1:
        d = json.load(open(p))
        THREADS = d.get("threads", 8)
        bpt = d["kv_bytes_per_token"]
        name = d["model"].split("/")[-1]
        print(f"\n== {name} ({d.get('host')}): {bpt:.0f} B/token [{d.get('kv_bpt_source')}], reload source "
              f"{'read-only ' + str(d.get('read_file')) if d.get('read_file') else 'scratch file'}")
        print(f"{'P':>6} {'L':>6} {'recompute ms':>12} {'paged reload ms':>15} {'speed-up':>8}  [measured]")
        lstar = {}
        for r in d["rows"]:
            k = paged_key(r)
            rl = r[k] if k else r[f"ssd_read_ms_x{THREADS}"]
            sp = r["recompute_ms"] / rl if rl else None
            print(f"{r['prefix']:6d} {r['new']:6d} {r['recompute_ms']:12.1f} {rl:15.2f} {sp:8.1f}")
            if rl < r["recompute_ms"]:
                lstar[r["prefix"]] = min(lstar.get(r["prefix"], 1 << 30), r["new"])
        pt = per_token(d)
        tables[name] = (pt, bpt)
        rows = []
        for P, (rc, ld) in pt.items():
            save = rc - ld                                              # ms of GPU time a reload saves per token
            pstar = (wear * bpt) / (dev_s * save / 1e3) if save > 0 else float("inf")
            G = bpt / (rc / 1e3) / 1e9
            rows.append({"prefix": P, "recompute_ms_per_tok": round(rc, 4), "reload_ms_per_tok": round(ld, 5),
                         "G_recompute_GBps": round(G, 3), "L_star_measured": lstar.get(P), "p_star": round(pstar, 3)})
            print(f"  P={P:6d}: recompute {rc:.3f} ms/tok, reload {ld:.4f} ms/tok, KV recompute rate G {G:.2f} GB/s, "
                  f"L* {lstar.get(P, '> grid')}, p* {pstar:.2f}  [p*: measured times x assumed prices]")
        res["models"][name] = {"bpt": bpt, "rows": rows}

    if a.spans:
        spans = list(csv.DictReader(open(a.spans)))
        by_run = {}
        for s in spans:
            by_run.setdefault((s["run"], s["pool_tokens"]), []).append(s)
        budgets = [float(x) for x in a.dwpd.split(",")]
        print(f"\nbudgeted admission over RQ1 spans ({a.spans}); savings = recompute seconds avoided [measured E1 rates]")
        res["admission"] = []
        for (run, pool), ss in sorted(by_run.items()):
            mname = next((m for m in tables if m.lower().replace("-", "_").replace(".", "_")[:12] in run.lower()), None)
            pt, bpt = tables[mname] if mname else next(iter(tables.values()))
            t0 = min(float(s["t_evict"]) for s in ss)
            t1 = max(float(s["t_evict"]) + (float(s["pause_s"]) if s["pause_s"] else 0) for s in ss)
            days = max(1e-9, (t1 - t0) / 86400)
            items = []
            for s in ss:
                rc, ld = nearest(pt, int(s["depth_tokens"]))
                tok = int(s["back_tokens"]) if int(s["came_back"]) else 0
                items.append({"bytes": int(s["tokens"]) * bpt, "save_s": tok * (rc - ld) / 1e3, "t": float(s["t_evict"])})
            total = sum(i["save_s"] for i in items)
            allb = sum(i["bytes"] for i in items)
            line = {"run": run, "pool_tokens": pool, "write_all_TB_per_day": round(allb / days / 1e12, 3),
                    "max_saving_s": round(total, 1)}
            for dw in budgets:
                cap = dw * a.drive_tb * 1e12 * days
                orc = sorted(items, key=lambda i: -i["save_s"] / i["bytes"])
                got = used = 0.0
                for i in orc:
                    if used + i["bytes"] > cap:
                        continue
                    used += i["bytes"]
                    got += i["save_s"]
                fifo_got = fifo_used = 0.0
                for i in sorted(items, key=lambda i: i["t"]):
                    if fifo_used + i["bytes"] > cap:
                        break
                    fifo_used += i["bytes"]
                    fifo_got += i["save_s"]
                line[f"dwpd{dw}"] = {"oracle_saved_s": round(got, 1), "oracle_bytes_TB": round(used / 1e12, 4),
                                     "write_on_evict_saved_s": round(fifo_got, 1),
                                     "write_on_evict_bytes_TB": round(fifo_used / 1e12, 4)}
            res["admission"].append(line)
            print(f"  {run} pool {pool}: write-all {line['write_all_TB_per_day']} TB/day, max saving {line['max_saving_s']} s; "
                  + "; ".join(f"{dw} DWPD: oracle {line[f'dwpd{dw}']['oracle_saved_s']} s vs write-on-evict "
                              f"{line[f'dwpd{dw}']['write_on_evict_saved_s']} s" for dw in budgets))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
        print(f"-> {a.out}")


THREADS = 8
if __name__ == "__main__":
    main()
