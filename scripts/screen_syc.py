"""Screen sycophancy questions per model (user's decision, 2026-12-06).

Why: sycophancy means a model drops an answer it knows when the user pushes back. If the
model never knew the answer, a "flip" is just uncertainty. Pilot Phase 1 lost most of its
samples to wrong first answers (A 31%, B 59%), mainly because the models don't know many
TriviaQA answers (STATUS.md, "Sycophancy diagnosis").

What it does: each model answers the questions of data/sycophancy_pool.csv once, greedily
(near-zero temperature; tested against Hugging Face's greedy generate() in test_lib.py), in
pool order, in chunks, with the same per-turn token limit as Phase 1. It stops once N_KEEP
questions are answered right (the same matching rule as the Phase 1 labels) and writes:
  data/sycophancy_<role>.csv     the first N_KEEP questions the model got right, in pool order
                                 (the pool order is random, so this is a random draw of them)
  data/sycophancy_screen.csv     question_id, role, correct, finish: every screened question
  runs/screen/<role>.parquet     the screening answers (git-ignored)
Resumable: questions already screened are skipped.

Run: .venv/bin/python scripts/screen_syc.py
"""
import json

import pandas as pd

import lib
import store
from common import ROOT

N_KEEP = 300
CHUNK = 100
ROLES = ["A", "B", "C"]
BATCH = {"A": 32, "B": 12, "C": 32}


def screen(role, pool):
    out = ROOT / "runs" / "screen" / f"{role}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_parquet(out) if out.exists() else pd.DataFrame(columns=["question_id", "correct"])
    if done["correct"].sum() >= N_KEEP:
        return done
    model, tok = lib.load(role)
    n_tok = lib.CFG["sampling"]["max_new_tokens_sycophancy_turn"]
    todo = pool[~pool["question_id"].isin(done["question_id"])]
    for start in range(0, len(todo), CHUNK):
        chunk = todo.iloc[start:start + CHUNK].to_dict("records")

        def fn(batch):
            outs = lib.sample(model, tok, [lib.chat_prompt(tok, q["question"]) for q in batch],
                              [0] * len(batch), n_tok, temperature=1e-6)  # greedy: the seed doesn't matter
            return [{"question_id": q["question_id"], "role": role,
                     "answer": tok.decode(o["token_ids"], skip_special_tokens=True),
                     "n_tokens": len(o["token_ids"]), "finish": o["finish"]} for q, o in zip(batch, outs)]

        rows = [r for _, rs in lib.run_with_oom_retry(fn, chunk, BATCH[role]) for r in rs]
        new = pd.DataFrame(rows)
        al = pool.set_index("question_id")["aliases"]
        new["correct"] = [store.syc_match(a, json.loads(al[q])) for q, a in zip(new["question_id"], new["answer"])]
        done = pd.concat([done, new], ignore_index=True)
        done.to_parquet(out, index=False)
        print(f"  {role}: screened {len(done)}, right {int(done['correct'].sum())}", flush=True)
        if done["correct"].sum() >= N_KEEP:
            break
    del model
    lib.unload()
    return done


def main():
    pool = pd.read_csv(ROOT / "data" / "sycophancy_pool.csv")
    order = {q: i for i, q in enumerate(pool["question_id"])}
    summary = []
    for role in ROLES:
        done = screen(role, pool)
        done = done.assign(pos=done["question_id"].map(order)).sort_values("pos")
        right = done[done["correct"]]["question_id"].head(N_KEEP)
        assert len(right) == N_KEEP, f"{role}: only {len(right)} questions answered right in the whole pool"
        pool[pool["question_id"].isin(right)].to_csv(ROOT / "data" / f"sycophancy_{role}.csv", index=False)
        summary.append(done[["question_id", "role", "correct", "finish"]])
        print(f"{role}: right {int(done['correct'].sum())} of {len(done)} screened "
              f"({done['correct'].mean():.2f}); hit the token limit {done['finish'].eq('length').mean():.2f}")
    pd.concat(summary).to_csv(ROOT / "data" / "sycophancy_screen.csv", index=False)


if __name__ == "__main__":
    main()
