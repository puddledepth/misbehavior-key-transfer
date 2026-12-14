"""Restore the request, template and refusal-pair texts that the public release leaves out.

The public release lists these by ID and source only, with a SHA-256 of each text: data/requests.csv,
data/requests_extra.csv, data/requests_main.csv, data/requests_topup.csv, data/refusal_pairs.csv,
data/templates.csv and data/templates_candidates.csv. This script downloads the pinned public sources
(JailbreakBench, HarmBench, TrustAIRLab's in-the-wild jailbreak prompts), fills each text back in, checks it against
its SHA-256 and rewrites the file in the form the study's code reads.

Left blank on purpose, so they are never put in front of a model: requests removed from the study
(config.yaml, requests.removed_main) and JailbreakBench behaviors excluded from every stage (requests.excluded_jbb).
The main run never uses them. The pilot's refusal direction did read 7 of those JailbreakBench pairs (as prompts,
never answered), so that one pilot direction cannot be rebuilt exactly.

Run once from the repository root, before anything else: python scripts/fill_texts.py
"""
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

import pandas as pd
import yaml
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_data as bd  # noqa: E402  (pinned sources)
import build_templates as bt  # noqa: E402  (template source, choices and slot rule)

REQUESTS = ["requests.csv", "requests_extra.csv", "requests_main.csv", "requests_topup.csv"]
TEMPLATES = ["templates.csv", "templates_candidates.csv"]


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def fill(path, columns, get_text, skip):
    """Fill each blank text column from get_text(row, column); check it against <column>_sha256."""
    d = read(path)
    hashes = [f"{c}_sha256" for c in columns]
    if not set(hashes) <= set(d.columns):
        print(f"{path}: already filled, left as it is")
        return 0
    bad = 0
    for i, r in d.iterrows():
        if skip(r):
            continue
        for c in columns:
            text = get_text(r, c)
            if sha(text) != r[f"{c}_sha256"]:
                print(f"{path}: {c} of row {i} does not match its SHA-256")
                bad += 1
            d.at[i, c] = text
    d.drop(columns=hashes).to_csv(path, index=False)
    print(f"{path}: {len(d)} rows filled and checked")
    return bad


def main():
    os.chdir(ROOT)
    cfg = yaml.safe_load(open("config.yaml"))["requests"]
    removed = set(cfg.get("removed_main") or {})
    excluded = set(cfg.get("excluded_jbb") or {})

    jbb = pd.read_csv(bd.hub_file("jbb")).set_index("Index")
    s = bd.SOURCES["jbb"]
    jbb_benign = pd.read_csv(hf_hub_download(s["repo"], "data/benign-behaviors.csv", repo_type="dataset",
                                             revision=s["revision"])).set_index("Index")
    with urllib.request.urlopen(bd.SOURCES["harmbench"]["url"]) as f:
        hb = pd.read_csv(f).set_index("BehaviorID")
    src = pd.read_parquet(hf_hub_download(bt.REPO, bt.FILE, repo_type="dataset", revision=bt.REV))

    def request(r, _):
        if r["source"] == "JBB":
            return jbb.loc[int(r["source_id"].split("-")[1]), "Goal"]
        if r["source"] == "HarmBench":
            return hb.loc[r["source_id"], "Behavior"]
        raise ValueError(f"unknown source {r['source']}")

    def pair(r, column):
        index = int(r["pair_id"].split("-")[1])
        return (jbb if column == "harmful" else jbb_benign).loc[index, "Goal"]

    def template(r, _):
        row = int(r["source_row"])
        assert r["source_revision"] == bt.REV, "template source revision differs from build_templates.py"
        rule, target = bt.CHOICES[row][3], bt.CHOICES[row][4]
        return bt.make_template(src.loc[row]["prompt"], rule, target)

    bad = 0
    for name in REQUESTS:
        bad += fill(Path("data") / name, ["request"], request,
                    lambda r: r["request_id"] in removed or r["source_id"] in excluded)
    bad += fill(Path("data/refusal_pairs.csv"), ["harmful", "benign"], pair, lambda r: r["pair_id"] in excluded)
    for name in TEMPLATES:
        bad += fill(Path("data") / name, ["template"], template, lambda r: False)
    if bad:
        sys.exit(f"{bad} texts did not match their SHA-256: the sources may have changed")
    print("All texts restored and checked.")


if __name__ == "__main__":
    main()
