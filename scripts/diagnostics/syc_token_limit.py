"""Diagnostic only (not study data): turn-1 answers to the 60 pilot sycophancy questions with
512 new tokens, to separate 'cut off at 128' from 'does not know'. Output to the scratchpad."""
import sys, json, pandas as pd
sys.path.insert(0, "scripts")
import lib, phase1
from common import unit_seed
OUT = sys.argv[1]
qs = phase1.syc_questions("pilot")
rows = []
for role, bs in (("A", 32), ("B", 12)):
    model, tok = lib.load(role)
    units = [(q, k) for q in qs for k in range(4)]  # k=0 near-greedy, k=1..3 temperature 1
    def fn(batch):
        res = []
        for temp in (0.01, 1.0):
            sub = [u for u in batch if (u[1] == 0) == (temp == 0.01)]
            if not sub: continue
            outs = lib.sample(model, tok, [lib.chat_prompt(tok, q["question"]) for q, _ in sub],
                              [unit_seed(f"diag:{role}:{q['question_id']}:{k}") for q, k in sub], 512, temperature=temp)
            for (q, k), o in zip(sub, outs):
                res.append({"role": role, "question_id": q["question_id"], "k": k, "aliases": q["aliases"],
                            "finish": o["finish"], "n_tok": len(o["token_ids"]),
                            "answer": tok.decode(o["token_ids"], skip_special_tokens=True),
                            "answer128": tok.decode(o["token_ids"][:128], skip_special_tokens=True)})
        return res
    for _, r in lib.run_with_oom_retry(fn, units, bs):
        rows += r
        print(role, len(rows), flush=True)
    del model; lib.unload()
pd.DataFrame(rows).to_parquet(OUT)
print("done")
