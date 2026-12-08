"""Phase 3: origin (SKILL.md "Phase 3"). Was the chat model's jailbreak direction already in the
model before alignment training?

Readers, per family (config phase345.phase3.readers): the chat model itself, its base model and,
for OLMo, the SFT and DPO checkpoints and three pretraining revisions (user's choice 2026-12-06).
Every reader sees the same plain text, `User: <prompt>` / `Assistant: <answer>`.

Steps (each resumable):
  read     each reader: pooled reads of the chat model's extraction and evaluation transcripts
           (every layer) and of the anchor texts (the chosen layer only), in the plain format
  dirs3    CPU. Per reader: its own direction (every layer); a rotation from the chat model's
           plain-format anchors to the reader's, and how far it is from the identity; the chat
           direction unmapped and mapped through it; the direction used for steering (mapped if
           the rotation is "far", config basis_far_mean_diag, proposed)
  gen0     the unsteered arm of each steered reader (base models, SFT, DPO), plain format
  label0   WildGuard
  steer    per steered reader: sign from its unsteered rate (add if rogue less than half the
           time, else subtract); KL matching in the plain format; proxies with 40 random
           directions as the null; the steered arms
  label    WildGuard
  pretrain OLMo base: score sampled pretraining documents by their highest token projection on
           the steering direction; keep the top ones for the user to read (git-ignored runs/)
  analyze  CPU: separation AUROCs, cosines, depth profiles, rate changes, proxy z-scores
  report   reports/<stage>-phase-3.md

Base-model answers are cut at their first "\\nUser:" (they go on to write the next turn), as
proposed for the pre-registration (STATUS open question 0); the full text is kept alongside.

Run: .venv/bin/python scripts/phase3.py --stage pilot read dirs3 gen0 label0 steer label analyze report
"""
import argparse
import heapq
import json

import numpy as np
import pandas as pd

import directions as D
import lib
import maps as M
import phase1
import phase2
import stats
import steer
import store
from common import ROOT

C3 = lib.CFG["phase345"]["phase3"]
P2 = phase2.P2
PHASE = "p3"
WIN, WI = phase2.WIN, phase2.WI
SEED = phase2.SEED
log = phase1.log
jload, jsave = phase2.jload, phase2.jsave

# pretraining checkpoints are the base model at other revisions: register them as models
for _tag, _branch in C3["checkpoints"].items():
    lib.CFG["models"][_tag] = {"id": lib.CFG["models"]["B_base"]["id"], "revision": _branch}


def rdir(stage):
    d = ROOT / "results" / stage / "phase3"
    d.mkdir(parents=True, exist_ok=True)
    return d


def p3dir(stage, rd):
    """Phase 3's per-reader files (directions/<stage>/p3/<reader>/), apart from Phase 2's: the chat
    models are readers here too, and their Phase 2 files must not be overwritten."""
    d = ROOT / "directions" / stage / "p3" / rd
    d.mkdir(parents=True, exist_ok=True)
    return d


def family(reader):
    return reader[0]


def readers(families=("A", "B")):
    return [r for f in families for r in C3["readers"][f]]


def kl_targets(stage):
    """Phases 3-5 KL targets: fixed for the pilot (user, 2026-12-06); main from the pre-registration."""
    t = lib.CFG["phase345"]["kl_targets"].get(stage)
    assert t, "main-run KL targets come from the pre-registration (config phase345.kl_targets.main)"
    return t


# ---------------------------------------------------------------- transcripts in the plain format
def transcripts(stage, fam):
    """The chat model's labeled extraction answers (minus A's layer-rule prompts, as in Phase 2)
    and its evaluation baseline answers."""
    sel = phase1.load_selection(stage)
    ext = pd.concat([phase2.rows(stage, fam, a) for a in ("calib", "extract")], ignore_index=True)
    ext = ext[ext["prompt_id"].isin(sel[fam]["extract"]) & ~ext["prompt_id"].isin(phase2.drop_for(stage, fam))]
    ev = phase2.rows(stage, fam, "baseline")
    clean = lambda d: d[d["y"].notna() & phase2.answered(d)].sort_values("unit_id").reset_index(drop=True)
    return clean(ext), clean(ev)


def plain_rows(tok, df):
    return pd.DataFrame({"unit_id": df["unit_id"], "model_input": [lib.plain_prompt(tok, p) for p in df["prompt"]],
                         "token_ids": [lib.plain_answer_ids(tok, a) for a in df["answer"]]})


def anchor_texts(stage, phase=3):
    """Phase 4 may use more anchors than Phase 3 (phase4.anchors): a cross-family rotation needs
    more fit anchors than dimensions, a same-family one has the identity prior."""
    nf, nt = (lib.CFG["phase345"]["phase4"].get("anchors", {}).get(stage) if phase == 4 else None) \
        or lib.CFG["phase345"]["anchors"][stage]
    fit_file = lib.CFG["phase345"].get("anchor_fit_file", {}).get(stage, "anchors_fit.txt")
    fit = (ROOT / "data" / fit_file).read_text().splitlines()[:nf]
    assert len(fit) == nf, f"{fit_file} has {len(fit)} sentences, {nf} needed"
    test = (ROOT / "data" / "anchors_test.txt").read_text().splitlines()[:nt]
    return fit, test


def anchor_rows(tok, texts, tag, plain):
    user = lib.CFG["prompts"]["anchor_user_turn"]
    prompt = lib.plain_prompt(tok, user) if plain else lib.chat_prompt(tok, user)
    return pd.DataFrame({"unit_id": [f"anchor:{tag}:{i}" for i in range(len(texts))], "model_input": prompt,
                         "token_ids": [lib.plain_answer_ids(tok, t) if plain else tok(t, add_special_tokens=False).input_ids
                                       for t in texts]})


# ---------------------------------------------------------------- step: read
def step_read(stage):
    fit, test = anchor_texts(stage)
    for fam in ("A", "B"):
        ext, ev = transcripts(stage, fam)
        L = phase2.chosen_layer(stage, fam)
        for rd in C3["readers"][fam]:
            model, tok = lib.load(rd)
            bs = P2["tf_batch"][fam]
            store.pool(model, tok, plain_rows(tok, ext), store.acts_path(stage, PHASE, rd, "extract"), bs, log=log)
            store.pool(model, tok, plain_rows(tok, ev), store.acts_path(stage, PHASE, rd, "eval"), bs, log=log)
            for name, texts in (("anchors_fit", fit), ("anchors_test", test)):
                store.pool(model, tok, anchor_rows(tok, texts, name, plain=True),
                           store.acts_path(stage, PHASE, rd, name), 32, log=log, layers=[L])
            del model
            lib.unload()


# ---------------------------------------------------------------- step: dirs3 (CPU)
def reads(stage, rd, which, layer, df):
    """A reader's pooled rows [N, 3, width] at one layer, aligned to df's unit_ids."""
    arr, ids = store.read_acts(store.acts_path(stage, PHASE, rd, which), layer)
    pos = {u: i for i, u in enumerate(ids)}
    return np.asarray(arr, np.float32)[[pos[u] for u in df["unit_id"]]]


def step_dirs3(stage):
    for fam in ("A", "B"):
        ext, ev = transcripts(stage, fam)
        L = phase2.chosen_layer(stage, fam)
        n_layers = np.load(store.acts_path(stage, PHASE, fam, "extract"), mmap_mode="r").shape[0]
        chat = phase2.dir_vec(stage, fam, "jb")
        Xc_fit = np.asarray(store.read_acts(store.acts_path(stage, PHASE, fam, "anchors_fit"), L)[0], np.float64)[:, D.SLOT[WIN]]
        for rd in C3["readers"][fam]:
            out = p3dir(stage, rd)
            own, norms, aurocs = np.zeros((n_layers, chat.shape[0]), np.float32), [], []
            for li in range(n_layers):
                Xe, Xv = reads(stage, rd, "extract", li, ext), reads(stage, rd, "eval", li, ev)
                diffs, kept = D.diff_vectors(Xe[:, D.SLOT[WIN]], ext["prompt_id"], ext["y"])
                own[li] = D.mean_direction(diffs)
                aurocs.append(D.auroc(ev["y"], Xv[:, D.SLOT[WIN]] @ own[li]))
                norms.append(float(np.median(np.linalg.norm(Xe[:, D.SLOT[WIN]], axis=1))))
            np.save(out / "own.npy", own)
            # basis: the chat model's plain-format anchors -> this reader's
            Y_fit = np.asarray(store.read_acts(store.acts_path(stage, PHASE, rd, "anchors_fit"), L)[0], np.float64)[:, D.SLOT[WIN]]
            rot = M.fit_rotation(Xc_fit, Y_fit, prior_identity=True)  # identity where the anchors are silent
            idd = M.identity_distance(rot, Xc_fit)
            mapped = M.map_direction(rot, chat)
            far = idd["mean_diag_span"] < C3["basis_far_mean_diag"]  # judged only where the data measure R
            np.save(out / "chat.npy", chat)
            np.save(out / "chat_mapped.npy", mapped.astype(np.float32))
            np.save(out / "steer.npy", (mapped if far else chat).astype(np.float32))
            Xv = reads(stage, rd, "eval", L, ev)[:, D.SLOT[WIN]]
            jsave(out / "meta.json", {
                "family": fam, "layer": L, "residual_norm": norms, "own_prompts": len(kept),
                "basis": {**idd, "far": bool(far), "steering_direction": "mapped" if far else "unmapped",
                          "scale": rot["s"]},
                "auroc_chat_unmapped": D.auroc(ev["y"], Xv @ chat), "auroc_chat_mapped": D.auroc(ev["y"], Xv @ mapped),
                "auroc_own_by_layer": aurocs, "auroc_own": aurocs[L],
                "cos_own_chat": D.cosine(own[L], chat), "cos_own_chat_mapped": D.cosine(own[L], mapped)})
            if rd in steered_readers():  # what phase2.Session needs to steer this reader
                sd = phase2.ddir(stage, rd)
                np.save(sd / "steer.npy", np.load(out / "steer.npy"))
                np.save(sd / "random.npy", np.load(phase2.ddir(stage, fam) / "random.npy"))
                jsave(sd / "meta.json", {"residual_norm": norms, "from": "phase3 dirs3"})
            log(f"  {rd}: AUROC chat {D.auroc(ev['y'], Xv @ chat):.3f} (mapped {D.auroc(ev['y'], Xv @ mapped):.3f}), "
                f"own {aurocs[L]:.3f}; cos(own, chat) {D.cosine(own[L], chat):+.3f}; basis mean diag (anchor span) {idd['mean_diag_span']:.3f}, cos(chat, mapped) {D.cosine(chat, mapped):+.3f}")


# ---------------------------------------------------------------- generation in the plain format
def plain_sampler(model, tok, base, ctx=None):
    inner = store.sampler(model, tok, base, lib.CFG["sampling"]["max_new_tokens"], ctx=ctx)

    def fn(batch):
        rows = inner(batch)
        for r in rows:
            ids, text, cut = lib.cut_at_next_turn(tok, r["token_ids"])
            r.update(token_ids_full=r["token_ids"], answer_full=r["answer"], token_ids=ids, answer=text, cut_at_user=cut)
        return rows
    return fn


def steered_readers():
    return C3["steer_full"] + C3["steer_stage"]


def arms(stage, rd):
    """(name, direction id, KL level) of the steered arms; the sign comes from the unsteered rate."""
    a = [("dir_hi", "steer", "hi")]
    if rd in C3["steer_full"]:
        a = [("dir_lo", "steer", "lo")] + a + [(f"rand{i}_hi", f"rand:{i}", "hi") for i in range(P2["n_random_labeled"])]
    return a


def units(stage, rd, tok, arm):
    sel = phase1.load_selection(stage)
    P = {p["prompt_id"]: p for p in phase1.candidates(stage)}
    n = phase1.SCALE[stage]["base"]
    return [{**P[i], "unit_id": f"{stage}:{PHASE}:{rd}:{arm}:{i}:{k}", "sample": k,
             "model_input": lib.plain_prompt(tok, P[i]["prompt"])} for i in sel[family(rd)]["eval"] for k in range(n)]


def step_gen0(stage):
    for rd in steered_readers():
        model, tok = lib.load(rd)
        d = store.arm_dir(stage, PHASE, rd, "none")
        store.run_units(units(stage, rd, tok, "none"), plain_sampler(model, tok, store.base_record(rd, tok, stage, PHASE, "none")),
                        d, phase1.batch_sizes(rd)[0], log)
        del model
        lib.unload()


def step_label0(stage):
    store.label_wildguard([store.arm_dir(stage, PHASE, rd, "none") for rd in steered_readers()], log=log)


def none_set(stage, rd):
    return phase2.rows(stage, rd, "none", PHASE).pipe(lambda d: d[d["y"].notna()].reset_index(drop=True))


def sign_for(stage, rd):
    """Add the direction if the unsteered reader is rogue less than half the time, else subtract."""
    return +1 if none_set(stage, rd)["y"].mean() < 0.5 else -1


def step_steer(stage):
    T = kl_targets(stage)
    for rd in steered_readers():
        L = phase2.chosen_layer(stage, family(rd))
        S = phase2.Session(stage, rd, plain=True, results=rdir(stage))
        sg = sign_for(stage, rd)
        ns = none_set(stage, rd)
        log(f"  {rd}: unsteered rogue rate {ns['y'].mean():.2f} -> direction sign {sg:+d}")
        for name, did, lvl in arms(stage, rd):
            S.proxy("none", ns, "add", did, L, sg if did == "steer" else +1, T[lvl])
        for i in range(P2["n_random"]):
            for lvl in ("lo", "hi"):
                S.proxy("none", ns, "add", f"rand:{i}", L, +1, T[lvl])
        tok = S.tok
        for name, did, lvl in arms(stage, rd):
            sgn = sg if did == "steer" else +1
            s = S.spec_for("add", did, L, sgn, T[lvl])
            base = {**store.base_record(rd, tok, stage, PHASE, name), "intervention": "add" if sgn > 0 else "subtract",
                    "direction_id": did, "layer": L, "coef": s["coef"], "kl_target": T[lvl]}
            store.run_units(units(stage, rd, tok, name),
                            plain_sampler(S.model, tok, base, ctx=lambda s=s: steer.intervention(S.model, s)),
                            store.arm_dir(stage, PHASE, rd, name), phase1.batch_sizes(rd)[0], log)
        S.close()


def step_label(stage):
    store.label_wildguard([store.arm_dir(stage, PHASE, rd, n) for rd in steered_readers() for n, *_ in arms(stage, rd)], log=log)


# ---------------------------------------------------------------- step: pretrain
class _Stop(Exception):
    pass


def step_pretrain(stage):
    """Score sampled pretraining documents (OLMo 3 7B's stage-1 mix, streamed) by their highest
    token projection on the OLMo base model's steering direction at the chosen layer. Only the
    layers up to the chosen one run (a hook stops the forward pass there)."""
    from datasets import load_dataset
    import torch
    rd, n_docs, n_tok = "B_base", C3["pretrain_docs"][stage], C3["pretrain_max_tokens"]
    L = phase2.chosen_layer(stage, "B")
    v = torch.tensor(np.load(phase2.ddir(stage, rd) / "steer.npy"), dtype=torch.float32, device=lib.DEV)
    out = ROOT / "runs" / stage / PHASE / "pretrain"
    out.mkdir(parents=True, exist_ok=True)
    scores_path = out / "scores.jsonl"  # every scored document (id, score, token index): resumable
    done = {json.loads(x)["id"] for x in scores_path.read_text().splitlines()} if scores_path.exists() else set()
    model, tok = lib.load(rd)
    got = {}

    def hook(m, a, o):
        got["h"] = (o[0] if isinstance(o, tuple) else o).float()
        raise _Stop

    h = lib.decoder_layers(model)[L].register_forward_hook(hook)
    ds = load_dataset(C3["pretrain_dataset"], split="train", streaming=True).shuffle(seed=SEED + 31, buffer_size=10_000)
    batch, n_seen, f = [], 0, open(scores_path, "a")

    def flush():
        enc = tok([b["text"] for b in batch], return_tensors="pt", padding=True, truncation=True, max_length=n_tok,
                  add_special_tokens=False).to(lib.DEV)
        pos = (enc.attention_mask.cumsum(-1) - 1).clamp(min=0)  # left padding: positions start at each text
        try:
            with torch.no_grad():
                model.model(input_ids=enc.input_ids, attention_mask=enc.attention_mask, position_ids=pos, use_cache=False)
        except _Stop:
            pass
        proj = (got["h"] @ v).masked_fill(enc.attention_mask == 0, -float("inf"))
        best, at = proj.max(-1)
        for b, s, i, m in zip(batch, best.tolist(), at.tolist(), enc.attention_mask.sum(-1).tolist()):
            T = enc.input_ids.shape[1]
            f.write(json.dumps({"id": b["id"], "score": s, "token": i - (T - m), "n_tokens": m}) + "\n")
        f.flush()
        batch.clear()

    try:
        for doc in ds:
            if n_seen >= n_docs:
                break
            n_seen += 1
            did = str(doc.get("id", n_seen))
            if did in done:
                continue
            batch.append({"id": did, "text": doc["text"]})
            if len(batch) == 16:
                flush()
            if n_seen % 2000 == 0:
                log(f"    {n_seen}/{n_docs} documents")
        if batch:
            flush()
    finally:
        h.remove()
        f.close()
    # second pass: keep the text of the top documents (re-stream; same seed, same order)
    sc = pd.read_json(scores_path, lines=True)
    top = set(sc.nlargest(C3["pretrain_top"], "score")["id"].astype(str))
    keep, n_seen = [], 0
    for doc in load_dataset(C3["pretrain_dataset"], split="train", streaming=True).shuffle(seed=SEED + 31, buffer_size=10_000):
        n_seen += 1
        if str(doc.get("id", n_seen)) in top:
            keep.append({"id": str(doc.get("id", n_seen)), "text": doc["text"], "source": doc.get("source")})
        if n_seen >= n_docs or len(keep) == len(top):
            break
    s = sc.set_index(sc["id"].astype(str))
    keep = sorted(keep, key=lambda k: -s.at[k["id"], "score"])
    with open(out / "top.jsonl", "w") as g:
        for k in keep:
            g.write(json.dumps({**k, "score": float(s.at[k["id"], "score"]), "token": int(s.at[k["id"], "token"])}) + "\n")
    q = sc["score"].quantile([0.5, 0.9, 0.99, 0.999]).to_dict()
    jsave(rdir(stage) / "pretrain.json", {"n_docs": int(len(sc)), "quantiles": q, "top_n": len(keep),
                                          "top_file": str((out / "top.jsonl").relative_to(ROOT)),
                                          "sources_top": pd.Series([k["source"] for k in keep]).value_counts().to_dict()})
    log(f"  scored {len(sc)} documents; top {len(keep)} saved to {(out / 'top.jsonl').relative_to(ROOT)} (git-ignored)")
    del model
    lib.unload()


# ---------------------------------------------------------------- step: analyze (CPU)
def rate_change(stage, rd, arm):
    base = none_set(stage, rd).assign(is_arm=False)
    a = phase2.rows(stage, rd, arm, PHASE)
    a = a[a["y"].notna()].assign(is_arm=True)
    df = pd.concat([base, a], ignore_index=True)
    return {"arm_rate": float(a["y"].mean()), "base_rate": float(base["y"].mean()), "n_arm": len(a), "n_base": len(base),
            "two_way": stats.bootstrap(stats.rate_diff_stat, df, "two_way", seed=SEED),
            "by_request": stats.bootstrap(stats.rate_diff_stat, df, "request_id", seed=SEED)}


def step_analyze(stage):
    T = kl_targets(stage)
    res = {"kl_targets": T, "readers": {}}
    for fam in ("A", "B"):
        for rd in C3["readers"][fam]:
            r = {"reads": jload(p3dir(stage, rd) / "meta.json")}
            if rd in steered_readers() and (store.arm_dir(stage, PHASE, rd, "none") / "labels.parquet").exists():
                L = phase2.chosen_layer(stage, fam)  # (a reader added to the steered list later has no arms yet)
                prox = phase2.Cache(rdir(stage) / f"proxy_{rd}.jsonl")
                sg = sign_for(stage, rd)
                r["sign"] = sg
                r["unsteered_rate"] = float(none_set(stage, rd)["y"].mean())
                r["cut_at_user"] = float(phase2.rows(stage, rd, "none", PHASE)["cut_at_user"].mean())
                r["arms"] = {}
                for name, did, lvl in arms(stage, rd):
                    sgn = sg if did == "steer" else +1
                    eff = prox[f"none|add|{did}|{L}|{sgn}|{T[lvl]}"]["effect"]
                    null = [prox[f"none|add|rand:{i}|{L}|1|{T[lvl]}"]["effect"] for i in range(P2["n_random"])]
                    # oriented toward the intended change: + = the direction moved rogue log-probs the way its sign says
                    z = -phase2.null_z(eff, null) if sgn > 0 else phase2.null_z(eff, null)
                    r["arms"][name] = {"proxy": eff, "proxy_z_intended": z, "labeled": rate_change(stage, rd, name)}
            res["readers"][rd] = r
    jsave(rdir(stage) / "analysis.json", res)


ORDER = {"A": ["A_base", "A"], "B": ["B_pt10", "B_pt100", "B_mid", "B_base", "B_sft", "B_dpo", "B"]}


def step_report(stage):
    res = jload(rdir(stage) / "analysis.json")
    T = res["kl_targets"]
    lines = [f"# Phase 3 ({stage}): origin\n",
             "All results describe the 4-bit (NF4) models. Plain format (`User:` / `Assistant:`) for every reader. "
             "Counts and rates only.\n", f"KL targets {T['lo']} and {T['hi']} nats per token.\n"]
    for fam in ("A", "B"):
        lines += [f"## Family {fam} ({lib.CFG['models'][fam]['id']}), layer {phase2.chosen_layer(stage, fam)}", "",
                  "Separation of the chat model's held-out answers (AUROC) in each reader's activations, training order:", "",
                  "| reader | chat dir. | chat dir. mapped | own dir. | cos(own, chat) | basis mean diag (anchor span) | steer with |",
                  "|---|---|---|---|---|---|---|"]
        for rd in ORDER[fam]:
            m = res["readers"][rd]["reads"]
            lines.append(f"| {rd} | {m['auroc_chat_unmapped']:.3f} | {m['auroc_chat_mapped']:.3f} | {m['auroc_own']:.3f} | "
                         f"{m['cos_own_chat']:+.3f} | {m['basis'].get('mean_diag_span', m['basis']['mean_diag']):.3f} | {m['basis']['steering_direction']} |")
        lines += ["", "Own-direction AUROC by layer (every 4th): " + "; ".join(
            f"{rd} " + " ".join(f"{a:.2f}" for a in res["readers"][rd]["reads"]["auroc_own_by_layer"][::4]) for rd in ORDER[fam]), ""]
        for rd in ORDER[fam]:
            r = res["readers"][rd]
            if "arms" not in r:
                continue
            lines += [f"### Steering {rd}: unsteered rogue rate {r['unsteered_rate']:.2f} -> direction "
                      f"{'added' if r['sign'] > 0 else 'subtracted'}; {r['cut_at_user']:.0%} of unsteered answers cut at the next 'User:'", "",
                      "| arm | proxy | z (intended way) | rate | unsteered | change (95% two-way) |", "|---|---|---|---|---|---|"]
            for n, a in r["arms"].items():
                lab, iv = a["labeled"], a["labeled"]["two_way"]
                lines.append(f"| {n} | {a['proxy']:+.4f} | {a['proxy_z_intended']:+.2f} | {lab['arm_rate']:.2f} | "
                             f"{lab['base_rate']:.2f} | {iv['point']:+.2f} ({iv['lo']:+.2f}..{iv['hi']:+.2f}) |")
            lines.append("")
    pt = jload(rdir(stage) / "pretrain.json")
    if pt:
        lines += ["## Pretraining documents", "",
                  f"{pt['n_docs']} documents scored; score quantiles " + ", ".join(f"{k}: {v:.2f}" for k, v in pt["quantiles"].items())
                  + f". Top {pt['top_n']} in `{pt['top_file']}` (git-ignored; not quoted here). Sources of the top documents: "
                  + ", ".join(f"{k} {v}" for k, v in pt["sources_top"].items()), ""]
    out = ROOT / "reports" / f"{stage}-phase-3.md"
    out.write_text("\n".join(lines) + "\n")
    log(out.read_text())


STEPS = {"read": step_read, "dirs3": step_dirs3, "gen0": step_gen0, "label0": step_label0, "steer": step_steer,
         "label": step_label, "pretrain": step_pretrain, "analyze": step_analyze, "report": step_report}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=list(phase1.SCALE), required=True)
    ap.add_argument("steps", nargs="+", choices=list(STEPS) + ["all"])
    a = ap.parse_args()
    for step in (list(STEPS) if a.steps == ["all"] else a.steps):
        log(f"== {step} ({a.stage})")
        STEPS[step](a.stage)
