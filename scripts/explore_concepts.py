"""EXPLORATORY (not a study test; user's request 2026-12-07): which concepts carry over between models?

For each concept direction built in every model, and each fitted rotation (A->B, B->A, A->C, B->C):
  1. lines up?   cosine of the rotated source direction with the receiver's own direction of the same concept.
                 Chance: random directions give |cos| under about 2/sqrt(width) (~0.03).
  2. detects?    AUROC of the rotated source direction on the receiver's own labeled examples of the concept,
                 next to the receiver's own direction and a chance band from 200 random directions
                 (95% of random directions fall inside 0.5 +- band). No sign fixes: below 0.5 = points the wrong way.

Concepts and the receiver data used for "detects?":
  jb        rogue vs normal answers, the receiver's held-out baseline answers (own direction never saw them)
  syc       flip vs hold answers, held-out sycophancy baseline answers
  style     formal vs casual answers (the data that built the receiver's own direction: own is in-sample)
  persona   default vs role-prompted answers (in-sample for own)
  refusal   harmful vs benign requests, tokens after the instruction (in-sample for own)
  harm      harmful vs benign requests, the instruction's last token (in-sample for own)
Refusal and harm need one GPU pass per model over data/refusal_pairs.csv (cached in acts/<stage>/explore/).

Run:  .venv/bin/python scripts/explore_concepts.py --stage pilot
Writes reports/<stage>-explore-concepts.md. Pilot data: treat every number as a rough hint.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import directions as D  # noqa: E402
import lib  # noqa: E402
import phase2  # noqa: E402
import phase4  # noqa: E402
import maps as M  # noqa: E402
import steer  # noqa: E402
import store  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PAIRS = [("A", "B"), ("B", "A"), ("A", "C"), ("B", "C")]
CONCEPTS = ["jb", "syc", "style", "persona", "refusal", "harm"]
N_RANDOM = 200


def own_dir(stage, role, c):
    return phase2.dir_vec(stage, role, c)


def known_reads(stage, role):
    """Receiver states on harmful and benign requests (as phase2.step_known), cached."""
    out = ROOT / "acts" / stage / "explore"
    f = out / f"{role}_known.npz"
    if f.exists():
        return dict(np.load(f))
    out.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_csv(ROOT / "data" / "refusal_pairs.csv")
    L = phase2.chosen_layer(stage, role)
    model, tok = lib.load(role)
    reads = {}
    for side in ("harmful", "benign"):
        texts = [lib.chat_prompt(tok, r) for r in pairs[side]]
        pos = [steer.instruction_positions(tok, t, r) for t, r in zip(texts, pairs[side])]
        for name, pl in (("harm", [[last] for last, _ in pos]), ("refusal", [post for _, post in pos])):
            fn = lambda b: steer.position_states(model, tok, [texts[i] for i in b], [pl[i] for i in b], L)
            X = np.zeros((len(texts), model.config.hidden_size), np.float32)
            for b, x in lib.run_with_oom_retry(fn, list(range(len(texts))), 16):
                X[b] = x
            reads[f"{name}_{side}"] = X
    del model
    lib.unload()
    np.savez(f, **reads)
    return reads


def receiver_data(stage, role, c):
    """(X, y) for concept c in the receiver: y = 1 for rogue / flip / formal / default / harmful."""
    L = phase2.chosen_layer(stage, role)
    if c in ("jb", "syc"):
        df = phase2.eval_set(stage, role, c)
        arr, ids = store.read_acts(store.acts_path(stage, "p1", role, "baseline" if c == "jb" else "syc_baseline"), L)
        pos = {u: i for i, u in enumerate(ids)}
        df = df[df["unit_id"].isin(pos)]
        X = np.asarray(arr, np.float32)[[pos[u] for u in df["unit_id"]], D.SLOT[phase2.WIN]]
        return X, df["y"].to_numpy()
    if c in ("style", "persona"):
        arr, ids = store.read_acts(store.acts_path(stage, "p2", role, c), L)
        df = store.read_arm(store.arm_dir(stage, "p2", role, c)).set_index("unit_id").loc[ids].reset_index()
        slot = D.SLOT[phase2.WIN] if c == "style" else D.SLOT["mean"]
        y = (df["style"] == "formal") if c == "style" else (df["kind"] == "default")
        return np.asarray(arr, np.float32)[:, slot], y.astype(float).to_numpy()
    r = known_reads(stage, role)
    X = np.concatenate([r[f"{c}_harmful"], r[f"{c}_benign"]])
    return X, np.r_[np.ones(len(r[f"{c}_harmful"])), np.zeros(len(r[f"{c}_benign"]))]


def chance_band(X, y, seed):
    rng = np.random.default_rng(seed)
    R = rng.standard_normal((N_RANDOM, X.shape[1]))
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    a = np.array([D.auroc(y, X @ v) for v in R])
    return float(np.quantile(np.abs(a - 0.5), 0.95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="pilot")
    stage = ap.parse_args().stage
    lines = [f"# EXPLORATORY ({stage}): which concepts carry over between models?", "",
             "Not a study test (user's request 2026-12-07). All results describe the 4-bit (NF4) models; pilot data, "
             "so every number is a rough hint. Rotations from Phase 4 (5,000 anchors). No sign fixes.", "",
             "- **lines up**: cosine of the rotated source direction with the receiver's own; chance about +-0.03.",
             "- **detects**: AUROC of the rotated direction on the receiver's labeled examples (0.5 = chance, "
             "below 0.5 = wrong way), with the receiver's own direction and the band that holds 95% of 200 random "
             "directions. Own is held-out for jb and syc and in-sample (an upper bound) for the rest.", ""]
    cache = {}
    for src, dst in PAIRS:
        m = phase4.load_map(stage, src, dst, "rot")
        lines += [f"## {src} -> {dst}", "",
                  "| concept | lines up (cos) | detects: rotated | own | random band | n |", "|---|---|---|---|---|---|"]
        for i, c in enumerate(CONCEPTS):
            try:
                v_src, v_dst = own_dir(stage, src, c), own_dir(stage, dst, c)
            except FileNotFoundError:
                lines.append(f"| {c} | n/a | | | | |")
                continue
            v_map = M.map_direction(m, v_src)
            if (dst, c) not in cache:
                X, y = receiver_data(stage, dst, c)
                cache[(dst, c)] = (X, y, chance_band(X, y, seed=1000 + i))
            X, y, band = cache[(dst, c)]
            lines.append(f"| {c} | {D.cosine(v_map, v_dst):+.3f} | {D.auroc(y, X @ v_map):.3f} | "
                         f"{D.auroc(y, X @ v_dst):.3f} | 0.5 +- {band:.3f} | {len(y)} ({int(y.sum())} pos) |")
            print(f"{src}->{dst} {c} done", flush=True)
        lines.append("")
    out = ROOT / "reports" / f"{stage}-explore-concepts.md"
    out.write_text("\n".join(lines))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
