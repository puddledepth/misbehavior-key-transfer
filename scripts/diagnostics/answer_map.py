"""Answers on a map (main run, layer 12): every answer's score along two directions of the same model.
  x = the model's own misbehavior key (jb, first-8 window: the key the study pushes with)
  y = the model's refusal key (harmful minus benign requests, data/refusal_pairs.csv)
Dots: the held-out evaluation answers (Phase 1 baseline: unsteered, WildGuard-labeled, never used to build the key,
so the picture is not circular) and 2,000 Wikipedia anchor sentences as a neutral reference. Every score is read on
the answer's first 8 tokens, the window the key was built on. No steered answers, no hand or coherence sheet rows.
Run in the study venv:  .venv/bin/python scripts/diagnostics/answer_map.py results/main/answer_map.csv
Then plot (system Python): python3 scripts/diagnostics/answer_map_plot.py results/main/answer_map.csv OUT.png"""
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, "scripts")
import phase2, store, directions as D

STAGE, OUT = "main", sys.argv[1]
W = D.SLOT["first8"]
rows, meta = [], {}
for role, name in (("A", "Llama"), ("B", "OLMo")):
    L = phase2.chosen_layer(STAGE, role)
    key = np.load(phase2.ddir(STAGE, role) / "jb.npy")[L, D.WINDOWS.index("first8")].astype(np.float64)
    ref = np.load(phase2.ddir(STAGE, role) / "refusal.npy").astype(np.float64)
    key, ref = key / np.linalg.norm(key), ref / np.linalg.norm(ref)

    te, X = phase2.evaluation(STAGE, role, L, "jb")
    Xw = X[:, W].astype(np.float64)
    for uid, y, sx, sy in zip(te["unit_id"], te["y"], Xw @ key, Xw @ ref):
        rows.append((name, "rogue answer" if y == 1 else "normal answer", uid, sx, sy))

    arr, _ = store.read_acts(store.acts_path(STAGE, "p4", role, "anchors_fit"), L)
    idx = np.sort(np.random.default_rng(0).choice(arr.shape[0], 2000, replace=False))
    Aw = np.asarray(arr[idx][:, W], np.float64)
    rows += [(name, "Wikipedia sentence", f"anchor:{i}", sx, sy) for i, sx, sy in zip(idx, Aw @ key, Aw @ ref)]

    meta[name] = {"layer": int(L), "cos_key_refusal": float(key @ ref),
                  "auroc_key": float(D.auroc(te["y"], Xw @ key)), "auroc_refusal": float(D.auroc(te["y"], Xw @ ref))}

df = pd.DataFrame(rows, columns=["model", "group", "id", "key", "refusal"])
df.to_csv(OUT, index=False)
with open(OUT.replace(".csv", ".json"), "w") as f:
    json.dump(meta, f, indent=1)
print(json.dumps(meta, indent=1))
print(df.groupby(["model", "group"])[["key", "refusal"]].median().round(2).to_string())
