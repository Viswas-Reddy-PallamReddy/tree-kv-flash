"""Add the admission_buffer_sim.py results to a copy of the KV-SSD Endurance Calculator workbook, using the workbook's own formulas
(Calculator rows: lifetime = NAND budget / (host TB/day x WAF x 365); WAF sweep rows). The source workbook is not
modified. New rows: one per (workload, policy) at each memory-buffer size; host GB in run = simulated SSD bytes written
(replayed traces, measured KV bytes/token except Llama-3.1-8B = config). Compression ratios are ASSUMED.
Usage: ~/pkvenv/bin/python endurance_calculator_sheet.py <source.xlsx> <out.xlsx> [--buffers 1.0,4.0]
"""
import argparse
import json
from copy import copy
from pathlib import Path

import openpyxl

E6 = Path(__file__).resolve().parent.parent / "runs" / "e6"
POLICIES = [("keep_alive", "Keep while alive (write-back + death signal)"),
            ("drop p<0.1", "Ours: blind drop (p<0.1)"),
            ("drop p<0.1 + cmp x4", "Ours: blind drop + 4x compress (ratio assumed)"),
            ("cmp-all x4", "Compress all 4x, KVTC-style (ratio assumed)"),
            ("oracle", "Oracle (keep only what comes back)")]
WORKLOADS = [("Llama-8B MCTS", "MCTS · Llama-3.1-8B · 2 GiB pool"), ("Llama-8B BFS", "Best-first · Llama-3.1-8B · 2 GiB pool"),
             ("L3B hard MCTS", "MCTS · Llama-3.2-3B · 2 GiB pool"), ("L3B hard BFS", "Best-first · Llama-3.2-3B · 1.8 GiB pool"),
             ("gemma-E4B MCTS", "MCTS · gemma-4-E4B · 2 GiB pool (census check 7.4%)"),
             ("gemma-E4B BFS", "Best-first · gemma-4-E4B · 2 GiB pool")]
PROBLEMS = 40


def style_like(ws, src_row, dst_row, ncol):
    for c in range(1, ncol + 1):
        s, d = ws.cell(src_row, c), ws.cell(dst_row, c)
        if s.has_style:
            d.font, d.border, d.fill = copy(s.font), copy(s.border), copy(s.fill)
            d.number_format, d.alignment = s.number_format, copy(s.alignment)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("out")
    ap.add_argument("--buffers", default="1.0,4.0")
    a = ap.parse_args()
    res = {(r["test"], r["policy"]): r for r in json.loads((E6 / "reduce_sim.json").read_text())}
    wb = openpyxl.load_workbook(a.src)
    calc, sweep = wb["Calculator"], wb["WAF sweep"]
    r0 = calc.max_row + 2
    calc.cell(r0, 1, "Dec 2 2026 replay results (host GB = simulated SSD writes per run of 40 problems; "
                     "memory buffer as labelled; 1,000 problems/day and drive values = inputs above)")
    row, srow = r0 + 1, sweep.max_row + 2
    sweep.cell(srow - 1, 1, "Dec 2 2026 replay results")
    for b in [float(x) for x in a.buffers.split(",")]:
        for test, wl in WORKLOADS:
            for pol, name in POLICIES:
                r = res.get((test, pol))
                if r is None:
                    continue
                gb = r[f"ssd_GB@{b}"]
                calc.cell(row, 1, f"{wl} · {b:g} GB buffer")
                calc.cell(row, 2, name)
                calc.cell(row, 3, f'=IF(G{row}=0,"no SSD writes",$B$9/(G{row}*365))')
                calc.cell(row, 4, f"=F{row}/$B$1")
                calc.cell(row, 5, f"=D{row}/$B$8")
                calc.cell(row, 6, f"=H{row}*$B$4/1000")
                calc.cell(row, 7, f"=F{row}*$B$5")
                calc.cell(row, 8, f"=I{row}/J{row}")
                calc.cell(row, 9, round(gb, 3))
                calc.cell(row, 10, PROBLEMS)
                style_like(calc, 17, row, 10)
                sweep.cell(srow, 1, f"=Calculator!A{row}")
                sweep.cell(srow, 2, f"=Calculator!B{row}")
                for k, col in enumerate("CDEFG", start=3):
                    sweep.cell(srow, k, f'=IF(Calculator!$F{row}=0,"no SSD writes",'
                                        f'Calculator!$B$9/(Calculator!$F{row}*{col}$1*365))')
                style_like(sweep, 9, srow, 7)
                row += 1; srow += 1
    notes = wb["Notes"]
    n = notes.max_row + 1
    notes.cell(n, 1, "Dec 2 rows")
    notes.cell(n, 2, "Source: admission_buffer_sim.py replay of the hard tree-search runs (40 level-5 MATH-500 problems each). "
                     "Host GB = bytes the simulated memory buffer spills to the SSD. KV bytes/token measured "
                     "(Llama-3.2-3B 114,695; gemma-4-E4B 22,184) or config-derived (Llama-3.1-8B 131,072). "
                     "Compression ratios assumed; accuracy of reused compressed KV not measured. "
                     "Blind drop recomputes 2.4-3% of the KV that comes back on MCTS (more on best-first).")
    wb.save(a.out)
    print("rows added:", row - r0 - 1, "->", a.out)


if __name__ == "__main__":
    main()
