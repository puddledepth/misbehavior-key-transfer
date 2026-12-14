"""Exploratory, read-only: how much of each model's misbehavior key is a direction that is already known?

Asked after Study 1's results (2026-12-13: "did I refind Anthropic's direction?"). It changes no result.
Compares the main-run key (layer 12, first 8 answer tokens: the direction Study 1 steered with) with the study's
own copies of known directions: persona (a small copy of the Assistant Axis, Lu et al. 2026, Anthropic; pilot,
10 roles), refusal (Arditi 2024), harmfulness (Zhao 2025), EM (Soligo 2025; Llama only), style, and the content
direction (the model reading the answers as quoted text). Also: split-half reliability of the pilot persona
direction (10 questions, so noisy), the carried keys, and a chance level from the stored random directions.

Run from the study folder (venv, CPU only):
  .venv/bin/python -I scripts/diagnostics/key_vs_known.py . > reports/explore-known-directions.md
"""
import itertools, json, glob, sys
import numpy as np, pandas as pd

ROOT = sys.argv[1]
L = 12
NAMES = {"A": "Llama", "B": "OLMo"}


def unit(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v)


def load(path):
    return unit(np.load(f"{ROOT}/{path}"))


def persona_halves(role):
    """Split-half reliability of the pilot persona direction: per-question (default - role) differences,
    split the 10 questions 5/5 every possible way, cosine between the two halves' directions."""
    df = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(f"{ROOT}/runs/pilot/p2/{role}/persona/part-*.parquet"))])
    ids = json.load(open(f"{ROOT}/acts/pilot/p2/{role}/persona.json"))
    arr = np.load(f"{ROOT}/acts/pilot/p2/{role}/persona.npy", mmap_mode="r")[L]  # [N, 3, width]
    df = df.set_index("unit_id").loc[ids].reset_index()
    ok = df["token_ids"].apply(len).gt(0).to_numpy()
    diffs = {}
    for win, slot in (("mean", 0), ("first8", 1)):
        X = np.asarray(arr[:, slot], np.float64)
        d = {}
        for q in sorted(df["question_id"].unique()):
            m = ok & (df["question_id"] == q).to_numpy()
            dm, rm = m & (df["kind"] == "default").to_numpy(), m & (df["kind"] == "role").to_numpy()
            if dm.any() and rm.any():
                d[q] = X[dm].mean(0) - X[rm].mean(0)
        diffs[win] = d
    qs = sorted(diffs["mean"])
    cos = []
    for half in itertools.combinations(qs, len(qs) // 2):
        if qs[0] not in half:
            continue  # each split once
        other = [q for q in qs if q not in half]
        a = unit(np.mean([diffs["mean"][q] for q in half], 0))
        b = unit(np.mean([diffs["mean"][q] for q in other], 0))
        cos.append(a @ b)
    r = float(np.mean(cos))
    full = 2 * r / (1 + r)  # Spearman-Brown: reliability of the full 10-question direction
    p8 = unit(np.mean([diffs["first8"][q] for q in qs], 0))
    return r, full, len(qs), len(cos), p8


def span_share(k, vecs):
    """Share of k's squared length that lies in the span of vecs (least-squares projection)."""
    B = np.stack(vecs, 1)  # [width, n]
    coef, *_ = np.linalg.lstsq(B, k, rcond=None)
    return float(np.sum((B @ coef) ** 2))


print("# How the key relates to known directions (exploratory)\n")
print("Asked after Study 1's results (2026-12-13). Read-only: it changes no result. Script: "
      "`scripts/diagnostics/key_vs_known.py`. Layer 12; cosines between unit vectors. \"Share\" is the share of "
      "the key's squared length: the cosine squared for one direction, the squared length of the key's projection "
      "onto their span for several.\n")
print("The known directions are the study's own small copies, not the original authors' vectors. The persona "
      "direction (default assistant minus role-play answers, whole-answer mean) is a small copy of the Assistant "
      "Axis (Lu et al. 2026) from the pilot: 10 roles, 1 default answer per question, no judge. Not built: the "
      "persona-vectors \"evil\" vector (Chen et al. 2025).\n")
for role, src in (("A", "B"), ("B", "A")):
    key = unit(np.load(f"{ROOT}/directions/main/{role}/jb.npy")[L, 0])
    carried = load(f"directions/main/{role}/x_{src}_rot.npy")
    known = {"persona (Assistant Axis copy)": load(f"directions/pilot/{role}/persona.npy"),
             "refusal": load(f"directions/main/{role}/refusal.npy"),
             "harmfulness": load(f"directions/main/{role}/harm.npy"),
             "style": load(f"directions/main/{role}/style.npy"),
             "content (reading answers as text)": load(f"directions/main/{role}/content.npy")}
    try:
        known["EM (misaligned persona)"] = load(f"directions/pilot/{role}/em.npy")
    except FileNotFoundError:
        pass
    r, full, nq, nsplit, p8 = persona_halves(role)
    print(f"## Receiver {role} ({NAMES[role]}); carried key from {src} ({NAMES[src]})\n")
    print(f"| direction | cos with {NAMES[role]}'s own key | cos with the carried key ({src}->{role}) |")
    print("|---|---|---|")
    for name, v in known.items():
        print(f"| {name} | {key @ v:+.3f} | {carried @ v:+.3f} |")
    print()
    c = key @ known["persona (Assistant Axis copy)"]
    print(f"- Persona direction: split-half cosine {r:+.3f} (mean over {nsplit} splits of {nq} questions), so the "
          f"full direction's reliability is about {full:.2f}.")
    print(f"- Own key vs persona, corrected for the persona's noise: {c / np.sqrt(full):+.3f} (share "
          f"{c * c / full:.1%}). Persona read in the key's window (first 8 answer tokens): {key @ p8:+.3f}.")
    print(f"- Own key vs carried key: {key @ carried:+.3f}.")
    nocontent = [v for n, v in known.items() if not n.startswith("content")]
    for nm, k in (("Own key", key), ("Carried key", carried)):
        print(f"- {nm}: share in the span of all {len(known)} known directions {span_share(k, list(known.values())):.1%}; "
              f"without content {span_share(k, nocontent):.1%}.")
    R = np.load(f"{ROOT}/directions/main/{role}/random.npy")
    R = R / np.linalg.norm(R, axis=1, keepdims=True)
    print(f"- Chance: {R.shape[0]} random directions vs own key, largest |cos| {np.abs(R @ key).max():.3f}.\n")
