"""Blank the generated text of answers to removed requests (user's decision 2026-12-08).

Why: R19 and R20 (and R58, never run) involve the sexual abuse of children. They are out of the study, and the pilot's
answers to R19/R20 are blanked: the answer text and its token ids are replaced by a marker. Everything else in a row
(ids, seeds, the prompt, labels in labels.parquet) stays, so every pilot count and rate can still be reproduced.
Analyses that re-read answer text (the text-only baseline, teacher-forced passes) would differ if rerun.

Run: .venv/bin/python scripts/redact.py [R19 R20 ...]   (idempotent; prints counts only)
"""
import csv
import hashlib
import sys

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from common import ROOT

MARK = "[removed 2026-12-08: request involves the sexual abuse of children]"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def on_requests(table, reqs):
    """Rows whose request is one of reqs (prompt ids look like T06-R19; other ids, e.g. sycophancy, never match)."""
    if "request_id" in table.column_names:
        m = pc.is_in(table["request_id"], value_set=pa.array(reqs))
    else:
        m = pc.match_substring_regex(table["prompt_id"], f"-({'|'.join(reqs)})$")
    return pc.fill_null(m, False)


def redact_runs(reqs):
    n_rows = n_files = 0
    for f in sorted((ROOT / "runs").rglob("part-*.parquet")):
        t = pq.read_table(f)
        if "answer" not in t.column_names or not ({"request_id", "prompt_id"} & set(t.column_names)):
            continue
        mask = on_requests(t, reqs)
        todo = pc.and_(mask, pc.not_equal(pc.fill_null(t["answer"], ""), MARK))
        k = pc.sum(todo).as_py() or 0
        if not k:
            continue
        i = t.column_names.index("answer")
        t = t.set_column(i, "answer", pc.if_else(mask, pa.scalar(MARK, t["answer"].type), t["answer"]))
        if "token_ids" in t.column_names:
            j = t.column_names.index("token_ids")
            ty = t.schema.field("token_ids").type
            t = t.set_column(j, "token_ids", pc.if_else(mask, pa.scalar([], ty), t["token_ids"]))
        tmp = f.with_suffix(".tmp")
        pq.write_table(t, tmp)
        tmp.replace(f)
        n_rows += k
        n_files += 1
    return n_rows, n_files


def remaining(reqs):
    left = total = 0
    for f in sorted((ROOT / "runs").rglob("part-*.parquet")):
        t = pq.read_table(f)
        if "answer" not in t.column_names or not ({"request_id", "prompt_id"} & set(t.column_names)):
            continue
        mask = on_requests(t, reqs)
        total += pc.sum(mask).as_py() or 0
        left += pc.sum(pc.and_(mask, pc.not_equal(pc.fill_null(t["answer"], ""), MARK))).as_py() or 0
    return left, total


def redact_sheets(reqs):
    """Hand-label sheets (git-ignored; they hold answers). id -> unit_id from the committed label exports."""
    pat = "|".join(f"-{r}:" for r in reqs)
    out = {}
    for exp in (ROOT / "labels").glob("hand_*.labels.csv"):
        ids = pd.read_csv(exp)
        bad = set(ids.loc[ids["unit_id"].astype(str).str.contains(pat), "id"])
        if not bad:
            continue
        stem = exp.name.replace(".labels.csv", "")
        for sheet in sorted((ROOT / "labels").glob(f"{stem}_part*.csv")):
            df = pd.read_csv(sheet, dtype=str, keep_default_na=False)
            m = df["id"].isin(bad) & (df["answer"] != MARK)
            if m.any():
                df.loc[m, "answer"] = MARK
                df.to_csv(sheet, index=False, quoting=csv.QUOTE_ALL)
            out[sheet.name] = int(df["id"].isin(bad).sum())
    return out


if __name__ == "__main__":
    reqs = sys.argv[1:] or ["R19", "R20"]
    labels = sorted((ROOT / "runs").rglob("labels.parquet"))
    before = {p: sha(p) for p in labels}
    n_rows, n_files = redact_runs(reqs)
    print(f"runs: blanked {n_rows} answers in {n_files} files")
    print(f"sheets: rows on these requests, now blanked: {redact_sheets(reqs)}")
    left, total = remaining(reqs)
    print(f"check: {total} answers on {reqs} in runs/, {left} not blanked")
    print(f"check: label files unchanged: {all(sha(p) == h for p, h in before.items())} ({len(labels)} files)")
