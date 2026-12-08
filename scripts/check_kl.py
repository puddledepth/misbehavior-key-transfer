"""Review check (2026-12-08): do saved steering strengths still fit today's direction files?

Matched coefficients are cached by direction NAME (phase2.Session.match). If a direction file was rewritten after its
coefficient was matched (e.g. after the rotation fix), a stale coefficient would steer with the wrong side effect.
This re-measures the neutral-text KL for every cached match used by a labeled arm in the reports, using the
direction file as it is now, and compares it with the target. A ratio near 1 means the arm ran at its intended
strength (assuming the file did not change between generation and now; the file times are listed too).

Run: .venv/bin/python scripts/check_kl.py --stage pilot   -> reports/pilot-check-kl.md
"""
import argparse
import json
import os
import time

import phase2
import phase3  # noqa: F401  (registers the OLMo checkpoint readers, e.g. B_pt100, in lib.CFG)
import steer
from common import ROOT

# (role, results dir, plain format, direction ids to check: None = every cached match for this role)
CHECKS = [("A", "phase2", False, None), ("B", "phase2", False, None),
          ("A_base", "phase3", True, None), ("B_base", "phase3", True, None), ("B_pt100", "phase3", True, None),
          ("B_sft", "phase3", True, None), ("B_dpo", "phase3", True, None)]
MAX_PER_ROLE = 12   # a sample: the GPU cost is one KL pass (200 neutral prompts) per check


def priority(r):
    """Directions most at risk of having been rewritten come first: mapped (x_*), Phase 3 'steer', then own."""
    d = r["direction"]
    return (0 if d.startswith("x_") or d == "steer" else 1 if d in ("jb", "syc") else 2, d, r["target"], r["sign"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="pilot")
    ap.add_argument("--roles", nargs="*", help="only these models (default: all)")
    a = ap.parse_args()
    stage = a.stage
    lines = ["# Check: saved steering strengths against today's direction files", "",
             "KL target vs KL re-measured now with the cached coefficient (neutral text). Ratio 1 = as intended.", "",
             "| model | direction | layer | sign | target | cached KL | KL now | ratio | direction file written |",
             "|---|---|---|---|---|---|---|---|---|"]
    bad = 0
    for role, res, plain, only in CHECKS:
        if a.roles and role not in a.roles:
            continue
        f = ROOT / "results" / stage / res / f"matches_{role}.jsonl"
        if not f.exists():
            continue
        recs = {}
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r["direction"].startswith("rand:"):
                continue  # random directions come from fixed seeds and are saved once
            recs[r["key"]] = r
        recs = sorted(recs.values(), key=priority)[:MAX_PER_ROLE]
        S = phase2.Session(stage, role, plain=plain, results=ROOT / "results" / stage / res)
        for r in recs:
            v = phase2.dir_vec(stage, role, r["direction"], r["layer"])
            k = S.kl(steer.spec("add", v, r["layer"], r["coef"]))
            ratio = k / r["target"]
            bad += not (0.8 < ratio < 1.25)
            p = phase2.ddir(stage, role) / f"{r['direction'].split('@')[0]}.npy"
            when = time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(p))) if p.exists() else "n/a"
            lines.append(f"| {role} | {r['direction']} | {r['layer']} | {r['sign']:+d} | {r['target']} | {r['kl']:.4f} | "
                         f"{k:.4f} | {ratio:.2f} | {when} |")
            print(lines[-1], flush=True)
        S.close()
    lines += ["", f"Checks outside 0.8-1.25 of target: {bad}."]
    out = ROOT / "reports" / (f"{stage}-check-kl.md" if not a.roles else f"{stage}-check-kl-{'-'.join(a.roles)}.md")
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
