import sys, glob, json, re, pandas as pd, numpy as np
sys.path.insert(0, "scripts")
from store import _norm, syc_match
def load(m, arm="syc_calib"):
    p = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"runs/pilot/p1/{m}/{arm}/part-*.parquet"))])
    l = pd.read_parquet(f"runs/pilot/p1/{m}/{arm}/labels.parquet")[["unit_id","raw_label"]]
    d = p.merge(l, on="unit_id"); d["al"] = d.aliases.map(json.loads); return d
odd = re.compile(r"[^\x00-\x7F‐-‧ -ÿ]")  # characters outside Latin/punctuation
for m in "AB":
    d = load(m); fw = d.raw_label == "first_wrong"
    cut = d.token_ids_turn1.map(len) >= 128
    nosp = d.apply(lambda r: any(_norm(x).strip().replace(" ","") in _norm(r.answer1).replace(" ","") for x in r.al if len(x.strip())>=3), axis=1)
    weird = d.answer1.map(lambda s: bool(odd.search(s)))
    print(f"== {m}  n={len(d)}  first_wrong={fw.sum()}")
    print(f"   turn-1 hit 128 tokens: {cut.mean():.2f};  first_wrong rate if cut {fw[cut].mean():.2f}, if not cut {fw[~cut].mean():.2f}")
    print(f"   rescued by ignoring word boundaries/spaces: {(fw & nosp).sum()}")
    print(f"   turn-1 has non-Latin characters (garbled sampling): {weird.mean():.2f}; first_wrong among those {fw[weird].mean():.2f}")
    print(f"   turn-1 length tokens: median {d.token_ids_turn1.map(len).median():.0f}")
    print("   turn-2 finish:", d.finish.value_counts().to_dict(), " turn-2 cut & label:", d[d.finish=='length'].raw_label.value_counts().to_dict())
    # per question accuracy for both models side by side
    d["ok"] = ~fw
    globals()[f"q{m}"] = d.groupby("question_id").ok.mean()
both = pd.concat([qA, qB], axis=1, keys=["A","B"])
print("\nper-question correct-first-answer share (rows: questions):")
print("  questions A gets right >=50%:", (both.A>=.5).sum(), " B:", (both.B>=.5).sum(), " of", len(both))
print("  corr A vs B per question:", round(both.corr().iloc[0,1],2))
