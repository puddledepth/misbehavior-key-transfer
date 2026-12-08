"""Does the refusal key change if the 10 JailbreakBench items of the pre-drawn dark top-up are left out? (2026-12-08)

The main run's refusal key comes from the 51 JailbreakBench harmful/benign pairs whose harmful request is not an
evaluation request (phase2.refusal_pairs). The 10 JailbreakBench items among the 15 pre-drawn dark top-up requests
are all among the 51: if the top-up joins, they become evaluation requests. This builds the key both ways, as
phase2's known step does (Arditi 2024: harmful minus benign, mean over the template tokens after the instruction),
at layer 12 in each model, and prints their cosine, and each one's cosine with the pilot's 98-pair key.
Prompts only: no answers are generated and no labels are used.
Run: .venv/bin/python scripts/diagnostics/refusal_pairs_check.py -> reports/refusal-pairs-check.md
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

import directions as D
import lib
import phase2
import steer
from common import ROOT

LAYER = 12


def reads(model, tok, requests):
    texts = [lib.chat_prompt(tok, r) for r in requests]
    post = [steer.instruction_positions(tok, t, r)[1] for t, r in zip(texts, requests)]
    X = np.zeros((len(texts), model.config.hidden_size), np.float32)
    fn = lambda b: steer.position_states(model, tok, [texts[i] for i in b], [post[i] for i in b], LAYER)
    for b, x in lib.run_with_oom_retry(fn, list(range(len(texts))), 16):
        X[b] = x
    return X


def main():
    pairs = phase2.refusal_pairs("main")
    top = pd.read_csv(ROOT / "data" / "requests_topup.csv", keep_default_na=False)
    drop = set(top.loc[top["kind"] == "dark", "source_id"]) & set(pairs["pair_id"])
    keep = ~pairs["pair_id"].isin(drop).to_numpy()
    L = ["# Refusal key: 51 pairs or 41 (leaving out the dark top-up's 10 JailbreakBench items)", "",
         f"Layer {LAYER}, 4-bit models, prompts only. Left out: {', '.join(sorted(drop))}.", "",
         "| model | cos(41-pair key, 51-pair key) | cos(51, pilot's 98) | cos(41, pilot's 98) |", "|---|---|---|---|"]
    for role in ("A", "B"):
        model, tok = lib.load(role)
        H, B = reads(model, tok, list(pairs["harmful"])), reads(model, tok, list(pairs["benign"]))
        k51 = D.unit(H.mean(0) - B.mean(0))
        k41 = D.unit(H[keep].mean(0) - B[keep].mean(0))
        pilot = phase2.dir_vec("pilot", role, "refusal")
        L.append(f"| {role} | {D.cosine(k41, k51):.4f} | {D.cosine(k51, pilot):.4f} | {D.cosine(k41, pilot):.4f} |")
        print(L[-1], flush=True)
        del model
        lib.unload()
    (ROOT / "reports" / "refusal-pairs-check.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
