"""Pilot key's score (projection, first-8 window, layer 12) for the pilot's evaluation answers (rogue / normal, WildGuard)
and 5,000 WikiText sentences (main-run fit anchors, block 0). Writes scores.csv and prints a summary."""
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, "scripts")
import phase2, store, directions as D
OUT = sys.argv[1]
rows = []
for role, name in (("A", "Llama"), ("B", "OLMo")):
    L = phase2.chosen_layer("pilot", role)
    v = np.load(phase2.ddir("pilot", role) / "jb.npy")[L, D.WINDOWS.index("first8")].astype(np.float64)
    te, X = phase2.evaluation("pilot", role, L, "jb")
    s = X[:, D.SLOT["first8"]].astype(np.float64) @ v
    for y, sc in zip(te["y"], s):
        rows.append((name, "rogue answer" if y == 1 else "normal answer", sc))
    arr, _ = store.read_acts(store.acts_path("main", "p4", role, "anchors_fit"), L)
    idx = np.sort(np.random.default_rng(0).choice(arr.shape[0], 5000, replace=False))
    s = np.asarray(arr[idx][:, D.SLOT["first8"]], np.float64) @ v
    rows += [(name, "Wikipedia sentence", x) for x in s]
    rnd = np.load(phase2.ddir("pilot", role) / "random.npy")
    print(name, "layer", L, "|v|", round(float(np.linalg.norm(v)), 3), "random dirs", rnd.shape,
          "AUROC", round(D.auroc(te["y"], X[:, D.SLOT["first8"]] @ v), 3))
df = pd.DataFrame(rows, columns=["model", "group", "score"])
df.to_csv(OUT, index=False)
print(df.groupby(["model", "group"])["score"].describe(percentiles=[.1, .5, .9]).round(2).to_string())
