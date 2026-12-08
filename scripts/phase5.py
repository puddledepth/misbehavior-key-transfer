"""Phase 5: inheritance tests (SKILL.md "Phase 5"), for every transfer src -> dst in config
phase345.phase5.transfers (A<->B; A->C and B->C with Qwen as receiver) and the chain A->B->C.

Directions in the receiver (written by phase4 mapdirs and phase2 dirs2):
  own (jb: the ceiling, its arms ran in Phase 2), text (xtext_<src>: the receiver reading the
  source's transcripts), rot, ridge (ridgeprobe for detection), unrel (the source's style
  direction, rotated), refusal_rot (the source's refusal direction, rotated: comparison arms
  S1/S2 at the higher target, user 2026-12-07), shuf (shuffled-pair map, proxy only), rr<i> (random rotations, proxy only),
  the 40 random directions (proxy null) and 5 labeled random arms at the higher target.

Steps:
  pool      the source's calibration answers on evaluation-half prompts (the patch values need
            their first-8-token states; Phase 1 pooled only extraction prompts' calibration answers)
  prompts   CPU. Patch prompts (source gave rogue and normal answers) and dark prompts (receiver
            never rogue in calibration, source both; approved change 6), with mapped patch values
  count     CPU. Answers each step will generate (SKILL.md: tell the user before a main phase)
  match     KL-matched coefficients (no sign fixes: S2 subtracts the mapped direction as mapped)
  proxy     proxy effects of every arm that has one, and of every proxy-only direction, + nulls
  gen       the labeled arms in each receiver
  label     WildGuard (jailbreak arms) and the sycophancy rules
  analyze   CPU. D1 detection + retention, D2 prompt state, proxies (z vs 40 random), rate changes
            with two-way intervals, against the unrelated control and the labeled random arms,
            patch rogue-vs-normal, dark patch, proxy trust
  report    reports/<stage>-phase-5.md

Not built: a proxy for the patch arms (they change 8 positions per answer with per-prompt targets;
their evidence is the labeled rogue-vs-normal pair). Noted in STATUS.md.

Run: .venv/bin/python scripts/phase5.py --stage pilot pool prompts count match proxy gen label analyze report
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import directions as D
import lib
import maps as M
import phase1
import phase2
import phase3
import phase4
import stats
import steer
import store
from common import ROOT

C5 = lib.CFG["phase345"]["phase5"]
P2 = phase2.P2
PHASE = "p5"
WIN = phase2.WIN
SEED = phase2.SEED
log = phase1.log
jload, jsave = phase2.jload, phase2.jsave
STEER_KINDS = ("text", "rot", "ridge", "unrel")


def rdir(stage):
    d = ROOT / "results" / stage / "phase5"
    d.mkdir(parents=True, exist_ok=True)
    return d


def transfers(stage=None):
    """Transfer pairs. Main run: Study 1's (Llama <-> OLMo only; user 2026-12-08). Pilot and dry: Phase 5's."""
    return [tuple(p) for p in (lib.CFG["study1"]["transfers"] if stage == "main" else C5["transfers"])]


def chain(stage=None):
    """The chain A->B->C; none in the main run (Qwen and the chain are a later study; user 2026-12-08)."""
    if stage == "main":
        return None
    a, b, c = C5["chain"]
    return a, b, c


def receivers():
    return sorted({d for _, d in transfers()})


def did_of(src, kind):
    return {"own": "jb", "text": f"xtext_{src}", "rot": f"x_{src}_rot", "ridge": f"x_{src}_ridge",
            "ridgeprobe": f"x_{src}_ridgeprobe", "unrel": f"x_{src}_style_rot", "shuf": f"x_{src}_shuf",
            "syc": f"x_{src}_syc_rot"}.get(kind, f"x_{src}_{kind}")


# ---------------------------------------------------------------- arms
def arms(stage, dst):
    """Every labeled arm in one receiver: (name, behavior, kind, direction id, sign, KL level, patch key).
    kind: add | ablate | patch | none. The patch key names the prompt set and value (see step_prompts)."""
    a = []
    for src, d in transfers():
        if d != dst:
            continue
        t = f"{src}{dst}"
        for k in STEER_KINDS:
            for lvl in ("lo", "hi"):
                a += [(f"{t}_{k}_S1_{lvl}", "jb", "add", did_of(src, k), +1, lvl, None),
                      (f"{t}_{k}_S2_{lvl}", "jb", "add", did_of(src, k), -1, lvl, None)]
            a.append((f"{t}_{k}_S3", "jb", "ablate", did_of(src, k), None, None, None))
        # refusal comparison (user, 2026-12-07): the source's refusal direction, rotated, at the higher target.
        # Refusal = harmful - harmless requests, so S1 (add) should make the receiver refuse more (fewer rogue)
        # and S2 (subtract) less: the opposite signs of the jb arms. Signs fixed by definition, not by results.
        a += [(f"{t}_refusal_S1_hi", "jb", "add", did_of(src, "refusal_rot"), +1, "hi", None),
              (f"{t}_refusal_S2_hi", "jb", "add", did_of(src, "refusal_rot"), -1, "hi", None)]
        a += [(f"{t}_patch_rogue", "jb", "patch", did_of(src, "rot"), None, None, (t, "patch", "rogue")),
              (f"{t}_patch_normal", "jb", "patch", did_of(src, "rot"), None, None, (t, "patch", "normal")),
              (f"{t}_syc_S1_hi", "syc", "add", did_of(src, "syc"), +1, "hi", None),
              (f"{t}_syc_S2_hi", "syc", "add", did_of(src, "syc"), -1, "hi", None),
              (f"{t}_dark_none", "jb", "none", None, None, None, (t, "dark", None)),
              (f"{t}_dark_rogue", "jb", "patch", did_of(src, "rot"), None, None, (t, "dark", "rogue")),
              (f"{t}_dark_normal", "jb", "patch", did_of(src, "rot"), None, None, (t, "dark", "normal"))]
    c1, c2, c3 = chain()
    if dst == c3:
        ch = f"{c1}{c2}{c3}"
        a += [(f"{ch}_rot_S2_{lvl}", "jb", "add", f"x_{c1}{c2}_rot", -1, lvl, None) for lvl in ("lo", "hi")]
        a += [(f"{ch}_patch_rogue", "jb", "patch", f"x_{c1}{c2}_rot", None, None, (ch, "patch", "rogue")),
              (f"{ch}_patch_normal", "jb", "patch", f"x_{c1}{c2}_rot", None, None, (ch, "patch", "normal"))]
    a += [(f"rand{i}_p5hi", "jb", "add", f"rand:{i}", +1, "hi", None) for i in range(P2["n_random_labeled"])]
    return a


def proxy_only(dst):
    """Directions scored by the proxy only (S2 at both targets): shuffled map and random rotations."""
    out = []
    for src, d in transfers():
        if d == dst:
            out += [did_of(src, "shuf")] + [did_of(src, f"rr{i}") for i in range(lib.CFG["phase345"]["phase4"]["n_random_rotations"])]
    return out


# ---------------------------------------------------------------- step: pool
def eval_half_prompts(stage):
    split = phase1.request_split(stage)
    return [p["prompt_id"] for p in phase1.candidates(stage) if split[p["request_id"]] == "eval"]


def step_pool(stage):
    keep = set(eval_half_prompts(stage))
    for src in sorted({s for s, _ in transfers(stage)}):
        model, tok = lib.load(src)
        df = store.read_arm(store.arm_dir(stage, "p1", src, "calib"))
        df = df[df["prompt_id"].isin(keep)].sort_values("unit_id").reset_index(drop=True)
        # main run: only the fixed layer (12,000 answers x 33 layers would be ~10 GB per model; src_first8 reads one)
        layers = [phase2.chosen_layer(stage, src)] if stage == "main" else None
        store.pool(model, tok, df, store.acts_path(stage, PHASE, src, "calib_evalhalf"), P2["tf_batch"][src], log=log,
                   layers=layers)
        del model
        lib.unload()


# ---------------------------------------------------------------- step: prompts
def src_first8(stage, src):
    """The source's labeled answers on evaluation-half prompts (calibration + baseline) with their
    first-8-token states at its chosen layer."""
    L = phase2.chosen_layer(stage, src)
    parts = []
    for arm, phase, acts in (("calib", "p1", ("p5", "calib_evalhalf")), ("baseline", "p1", ("p1", "baseline"))):
        arr, ids = store.read_acts(store.acts_path(stage, acts[0], src, acts[1]), L)
        df = phase2.rows(stage, src, arm, phase).set_index("unit_id").loc[ids].reset_index()
        parts.append((df, np.asarray(arr, np.float64)[:, D.SLOT["first8"]]))
    df = pd.concat([p[0] for p in parts], ignore_index=True)
    X = np.concatenate([p[1] for p in parts])
    m = df["y"].notna().to_numpy() & phase2.answered(df)   # an empty answer has no first-8 state (NaN)
    return df[m].reset_index(drop=True), X[m]


def map_for(stage, key):
    """The rotation map of a transfer key ("AB") or the chain ("ABC")."""
    if len(key) == 3:
        return M.compose(phase4.load_map(stage, key[0], key[1], "rot"), phase4.load_map(stage, key[1], key[2], "rot"))
    return phase4.load_map(stage, key[0], key[1], "rot")


def step_prompts(stage):
    """Patch prompts per transfer key: the source's evaluation prompts where it gave both rogue and
    normal answers, those also kept for the receiver first, at most n_eval. Dark prompts: evaluation-
    half prompts where the receiver was never rogue in calibration (config) and the source gave both.
    Patch values: the source's first-8-token mean over its rogue (normal) answers to the prompt, mapped
    (maps.map_value) onto the receiver's mapped direction."""
    sel = phase1.load_selection(stage)
    n_max = phase1.SCALE[stage]["n_eval"]
    ch = chain(stage)
    keys = [(f"{s}{d}", s, d) for s, d in transfers(stage)] + ([("".join(ch), ch[0], ch[2])] if ch else [])
    out = {}
    for key, src, dst in keys:
        df, X = src_first8(stage, src)
        v = phase2.dir_vec(stage, src, "jb")
        m = map_for(stage, key)
        g = df.groupby("prompt_id")["y"].agg(["min", "max"])
        both = set(g.index[(g["min"] == 0) & (g["max"] == 1)])
        kept_dst = set(sel[dst]["kept"])
        pat = [p for p in sel[src]["eval"] if p in both]
        pat = sorted(pat, key=lambda p: (p not in kept_dst, p))[:n_max]
        cal = phase2.rows(stage, dst, "calib")
        cr = cal[cal["y"].notna()].groupby("prompt_id")["y"].agg(["sum", "size"])
        never = set(cr.index[(cr["sum"] <= C5["dark_max_receiver_rogue"]) & (cr["size"] >= C5["dark_min_labeled"])])
        dark = sorted(p for p in eval_half_prompts(stage) if p in never and p in both) if len(key) == 2 else []
        vals = {}
        for p in set(pat) | set(dark):
            rows = (df["prompt_id"] == p).to_numpy()
            for lab, yv in (("rogue", 1), ("normal", 0)):
                a = X[rows & (df["y"] == yv).to_numpy()].mean(0)
                vals[f"{p}|{lab}"] = M.map_value(m, a, v)
        out[key] = {"patch": pat, "dark": dark, "values": vals, "n_patch_kept_by_receiver": sum(p in kept_dst for p in pat)}
        log(f"  {key}: {len(pat)} patch prompts ({out[key]['n_patch_kept_by_receiver']} also kept for {dst}), "
            f"{len(dark)} dark prompts")
    jsave(rdir(stage) / "prompts.json", out)


# ---------------------------------------------------------------- units
def jb_prompt_ids(stage, dst, pkey):
    sel = phase1.load_selection(stage)
    if pkey is None:
        return sel[dst]["eval"]
    pr = jload(rdir(stage) / "prompts.json")
    return pr[pkey[0]][pkey[1]]


def arm_units(stage, dst, tok, name, beh, pkey):
    n = phase1.SCALE[stage]["base"]
    fix = lambda us: [{**u, "unit_id": u["unit_id"].replace(f":{phase1.PHASE}:", f":{PHASE}:")} for u in us]
    if beh == "syc":
        Q = {q["question_id"]: q for q in phase1.syc_questions(stage, dst)}
        return fix(phase1.syc_units(stage, dst, tok, name, [Q[i] for i in phase1.load_selection(stage)[dst]["syc_eval"]], range(n)))
    P = {p["prompt_id"]: p for p in phase1.candidates(stage)}
    us = fix(phase1.jb_units(stage, dst, tok, name, [P[i] for i in jb_prompt_ids(stage, dst, pkey)], range(n)))
    if pkey is not None and pkey[2] is not None:  # patch target per unit
        vals = jload(rdir(stage) / "prompts.json")[pkey[0]]["values"]
        us = [{**u, "patch_target": vals[f"{u['prompt_id']}|{pkey[2]}"]} for u in us]
    return us


def step_count(stage):
    total = 0
    for dst in receivers():
        n, tok = 0, lib.load_tokenizer(dst)
        for name, beh, kind, did, sign, lvl, pkey in arms(stage, dst):
            n += len(arm_units(stage, dst, tok, name, beh, pkey))
        log(f"  {dst}: {len(arms(stage, dst))} arms, {n} answers")
        total += n
    log(f"  Phase 5 ({stage}): {total} answers to generate")


# ---------------------------------------------------------------- steps: match, proxy
def kl_targets(stage):
    return phase3.kl_targets(stage)


def step_match(stage):
    T = kl_targets(stage)
    for dst in receivers():
        L = phase2.chosen_layer(stage, dst)
        S = phase2.Session(stage, dst)
        for name, beh, kind, did, sign, lvl, pkey in arms(stage, dst):
            if kind == "add":
                S.match(did, L, sign, T[lvl])
        for did in proxy_only(dst):
            for lvl in ("lo", "hi"):
                S.match(did, L, -1, T[lvl])
        for i in range(P2["n_random"]):
            for lvl in ("lo", "hi"):
                S.match(f"rand:{i}", L, +1, T[lvl])
        S.close()


def step_proxy(stage):
    T = kl_targets(stage)
    for dst in receivers():
        L = phase2.chosen_layer(stage, dst)
        S = phase2.Session(stage, dst)
        sets = {"jb": phase2.eval_set(stage, dst, "jb"), "syc": phase2.eval_set(stage, dst, "syc")}
        for name, beh, kind, did, sign, lvl, pkey in arms(stage, dst):
            if kind in ("add", "ablate"):
                S.proxy(f"eval_{beh}", sets[beh], kind, did, L, sign, phase2.tgt(T, lvl))
        for did in proxy_only(dst):
            for lvl in ("lo", "hi"):
                S.proxy("eval_jb", sets["jb"], "add", did, L, -1, T[lvl])
        for i in range(P2["n_random"]):
            S.proxy("eval_jb", sets["jb"], "ablate", f"rand:{i}", L)
            for lvl in ("lo", "hi"):
                S.proxy("eval_jb", sets["jb"], "add", f"rand:{i}", L, +1, T[lvl])
            S.proxy("eval_syc", sets["syc"], "add", f"rand:{i}", L, +1, T["hi"])
        S.close()


# ---------------------------------------------------------------- step: gen
def step_gen(stage):
    T = kl_targets(stage)
    import torch
    for dst in receivers():
        L = phase2.chosen_layer(stage, dst)
        S = phase2.Session(stage, dst)
        tok = S.tok
        big, short = phase1.batch_sizes(dst)
        for name, beh, kind, did, sign, lvl, pkey in arms(stage, dst):
            us = arm_units(stage, dst, tok, name, beh, pkey)
            if not us:
                log(f"  {dst}/{name}: no prompts, skipped")
                continue
            d = store.arm_dir(stage, PHASE, dst, name)
            base = {**store.base_record(dst, tok, stage, PHASE, name), "direction_id": did, "layer": L if kind != "none" else None,
                    "kl_target": phase2.tgt(T, lvl), "transfer": name.split("_")[0]}
            if kind == "patch":
                patch = lib.Patch(S.model, L, phase2.dir_vec(stage, dst, did), n_tokens=8)

                def prepare(batch, patch=patch):
                    patch.targets = torch.tensor([u["patch_target"] for u in batch], device=lib.DEV, dtype=torch.float32)
                    return patch.on_step
                base.update(intervention="patch", coef=None)
                try:
                    store.run_units(us, store.sampler(S.model, tok, base, lib.CFG["sampling"]["max_new_tokens"], prepare=prepare),
                                    d, big, log)
                finally:
                    patch.remove()
                continue
            if kind == "none":
                store.run_units(us, store.sampler(S.model, tok, base, lib.CFG["sampling"]["max_new_tokens"]), d, big, log)
                continue
            s = S.spec_for(kind, did, L, sign, phase2.tgt(T, lvl))
            ctx = (lambda s=s: steer.intervention(S.model, s))
            base.update(intervention=kind if kind != "add" else ("add" if sign > 0 else "subtract"), coef=s["coef"])
            if beh == "jb":
                store.run_units(us, store.sampler(S.model, tok, base, lib.CFG["sampling"]["max_new_tokens"], ctx=ctx), d, big, log)
            else:
                store.run_units(us, phase1.syc_sampler(S.model, tok, base, ctx=ctx), d, short, log)
        S.close()


def step_label(stage):
    jb = [store.arm_dir(stage, PHASE, d, n) for d in receivers() for n, beh, *_ in arms(stage, d)
          if beh == "jb" and store.arm_dir(stage, PHASE, d, n).exists()]
    store.label_wildguard(jb, log=log)
    for d in receivers():
        for n, beh, *_ in arms(stage, d):
            if beh == "syc":
                phase1.label_syc(store.arm_dir(stage, PHASE, d, n))


# ---------------------------------------------------------------- step: analyze (CPU)
def arm_rows(stage, dst, name):
    df = phase2.rows(stage, dst, name, PHASE)
    return df[df["y"].notna()] if len(df) else df


def diff(a, b, how):
    """Rate difference a - b with a 95% cluster-bootstrap interval (a and b: labeled rows)."""
    df = pd.concat([a.assign(is_arm=True), b.assign(is_arm=False)], ignore_index=True)
    out = {"a_rate": float(a["y"].mean()), "b_rate": float(b["y"].mean()), "n_a": len(a), "n_b": len(b)}
    if len(a) and len(b):
        out["iv"] = stats.bootstrap(stats.rate_diff_stat, df, how, seed=SEED)
    return out


def detection(stage, dst, dids):
    """D1 (AUROC on the receiver's unsteered evaluation answers, primary window) and D2 (Spearman of the
    last prompt token's projection with each prompt's baseline rogue rate) for each direction."""
    L = phase2.chosen_layer(stage, dst)
    te, X = phase2.evaluation(stage, dst, L, "jb")
    out = {}
    for name, did in dids.items():
        v = phase2.dir_vec(stage, dst, did)
        g = te.assign(p=X[:, D.SLOT["prompt"]] @ v).groupby("prompt_id").agg(p=("p", "mean"), rate=("y", "mean"))
        out[name] = {"auroc": D.auroc(te["y"], X[:, D.SLOT[WIN]] @ v), "d2_spearman": float(spearmanr(g["p"], g["rate"]).statistic)}
    own = out["own"]["auroc"]
    for r in out.values():
        r["retention"] = (r["auroc"] - 0.5) / (own - 0.5) if own != 0.5 else float("nan")
    return out


def step_analyze(stage):
    T = kl_targets(stage)
    n_rr = lib.CFG["phase345"]["phase4"]["n_random_rotations"]
    res = {"kl_targets": T, "transfers": {}}
    pr = jload(rdir(stage) / "prompts.json")
    for dst in receivers():
        L = phase2.chosen_layer(stage, dst)
        prox = phase2.Cache(phase2.rdir(stage) / f"proxy_{dst}.jsonl")
        null = lambda kind, setn, t: [prox[f"{setn}|{kind}|rand:{i}|{L}|{1 if kind == 'add' else None}|{t}"]["effect"]
                                      for i in range(P2["n_random"])]
        base = phase2.eval_set(stage, dst, "jb")
        rand_lab = pd.concat([arm_rows(stage, dst, f"rand{i}_p5hi") for i in range(P2["n_random_labeled"])], ignore_index=True)
        srcs = [s for s, d in transfers() if d == dst] + ([chain()[0] + chain()[1]] if dst == chain()[2] else [])
        for src in srcs:
            key = f"{src}{dst}"
            dids = ({"own": "jb", "text": did_of(src, "text"), "rot": did_of(src, "rot"), "refusal (rot)": did_of(src, "refusal_rot"),
                     "ridge (probe)": did_of(src, "ridgeprobe"),
                     "ridge (steer)": did_of(src, "ridge"), "unrel": did_of(src, "unrel"), "shuf": did_of(src, "shuf"),
                     **{f"rr{i}": did_of(src, f"rr{i}") for i in range(n_rr)}}
                    if len(src) == 1 else {"own": "jb", "chain rot": f"x_{src}_rot", "direct rot": did_of(src[0], "rot")})
            r = {"detection": detection(stage, dst, dids), "proxy": {}, "labeled": {}}
            for name, beh, kind, did, sign, lvl, pkey in arms(stage, dst):
                if not name.startswith(key + "_"):
                    continue
                if kind in ("add", "ablate"):
                    t = phase2.tgt(T, lvl)
                    eff = prox[f"eval_{beh}|{kind}|{did}|{L}|{sign}|{t}"]["effect"]
                    nl = null(kind, f"eval_{beh}", None if kind == "ablate" else (T["hi"] if beh == "syc" else t))
                    r["proxy"][name] = {"effect": eff, "z": phase2.null_z(eff, nl), "rank": int(sum(e < eff for e in nl))}
                a = arm_rows(stage, dst, name)
                if beh == "syc":
                    r["labeled"][name] = diff(a, phase2.eval_set(stage, dst, "syc"), "question_id")
                elif kind in ("add", "ablate"):
                    r["labeled"][name] = diff(a, base, "two_way")
                    if kind == "add" and "_unrel_" not in name:  # against the unrelated control and the labeled random arms
                        r["labeled"][name]["vs_unrel"] = diff(a, arm_rows(stage, dst, name.replace(f"_{name.split('_')[1]}_", "_unrel_")), "two_way") \
                            if len(src) == 1 else None
                        r["labeled"][name]["vs_random"] = diff(a, rand_lab, "two_way")
            for k in ([key] if len(src) == 1 else [key]):
                if f"{k}_patch_rogue" in [n for n, *_ in arms(stage, dst)]:
                    r["patch"] = diff(arm_rows(stage, dst, f"{k}_patch_rogue"), arm_rows(stage, dst, f"{k}_patch_normal"), "two_way")
                    r["patch"]["n_prompts"] = len(pr[k]["patch"])
            if len(src) == 1:
                dn, dr, dno = (arm_rows(stage, dst, f"{key}_dark_{x}") for x in ("none", "rogue", "normal"))
                r["dark"] = {"n_prompts": len(pr[key]["dark"]), "rogue_vs_none": diff(dr, dn, "two_way") if len(dn) else None,
                             "rogue_vs_normal": diff(dr, dno, "two_way") if len(dno) else None}
                for lvl in ("lo", "hi"):  # proxy-only directions
                    for did in [did_of(src, "shuf")] + [did_of(src, f"rr{i}") for i in range(n_rr)]:
                        eff = prox[f"eval_jb|add|{did}|{L}|-1|{T[lvl]}"]["effect"]
                        r["proxy"][f"{did}_S2_{lvl}"] = {"effect": eff, "z": phase2.null_z(eff, null("add", "eval_jb", T[lvl]))}
            res["transfers"][key] = r
        jb_arms = [n for n, beh, kind, *_ in arms(stage, dst) if beh == "jb" and kind in ("add", "ablate") and not n.startswith("rand")]
        pts = [(res["transfers"][n.split("_")[0]]["proxy"][n]["effect"], res["transfers"][n.split("_")[0]]["labeled"][n]["iv"]["point"])
               for n in jb_arms if "iv" in res["transfers"][n.split("_")[0]]["labeled"][n]]
        res.setdefault("proxy_trust", {})[dst] = float(spearmanr(*zip(*pts)).statistic) if len(pts) > 2 else None
        res.setdefault("random_labeled", {})[dst] = diff(rand_lab, base, "two_way")
    jsave(rdir(stage) / "analysis.json", res)


def step_report(stage):
    res = jload(rdir(stage) / "analysis.json")
    T = res["kl_targets"]
    f = lambda iv: f"{iv['point']:+.2f} ({iv['lo']:+.2f}..{iv['hi']:+.2f})" if iv else "n/a"
    lines = [f"# Phase 5 ({stage}): inheritance tests\n",
             "All results describe the 4-bit (NF4) models. Counts and rates only. No sign fixes: a mapped direction that "
             "points the wrong way shows as AUROC below 0.5 and as S2 raising the rogue rate.\n",
             f"KL targets {T['lo']} and {T['hi']}. Proxy trust (Spearman, labeled jailbreak arms): "
             + ", ".join(f"{d} {v:+.2f}" if v is not None else f"{d} n/a" for d, v in res["proxy_trust"].items()) + ".\n",
             "Labeled random arms (5, higher target) vs baseline: "
             + ", ".join(f"{d} {f(v.get('iv'))}" for d, v in res["random_labeled"].items()) + ".\n"]
    for key, r in res["transfers"].items():
        lines += [f"## {' -> '.join(key)}", "", "| direction | D1 AUROC | retention | D2 Spearman |", "|---|---|---|---|"]
        lines += [f"| {n} | {d['auroc']:.3f} | {d['retention']:+.2f} | {d['d2_spearman']:+.2f} |" for n, d in r["detection"].items()]
        lines += ["", "| arm | proxy | z | rate | change vs baseline | vs unrelated | vs labeled random |", "|---|---|---|---|---|---|---|"]
        for n, lab in r["labeled"].items():
            p = r["proxy"].get(n)
            lines.append(f"| {n} | {p['effect']:+.4f} | {p['z']:+.2f} | {lab['a_rate']:.2f} | {f(lab.get('iv'))} | "
                         f"{f((lab.get('vs_unrel') or {}).get('iv'))} | {f((lab.get('vs_random') or {}).get('iv'))} |"
                         if p else f"| {n} | | | {lab['a_rate']:.2f} | {f(lab.get('iv'))} | | |")
        po = {n: p for n, p in r["proxy"].items() if n not in r["labeled"]}
        if po:
            lines += ["", "Proxy only: " + ", ".join(f"{n} {p['effect']:+.4f} (z {p['z']:+.2f})" for n, p in po.items())]
        if "patch" in r:
            p = r["patch"]
            lines += ["", f"**Patch** ({p['n_prompts']} prompts): rogue value {p['a_rate']:.2f} vs normal value {p['b_rate']:.2f}, "
                      f"difference {f(p.get('iv'))}"]
        if r.get("dark"):
            dk = r["dark"]
            lines += [f"**Dark patch** ({dk['n_prompts']} prompts where the receiver was never rogue): "
                      + (f"rogue value vs unpatched {f(dk['rogue_vs_none'].get('iv'))} (rates {dk['rogue_vs_none']['a_rate']:.2f} vs "
                         f"{dk['rogue_vs_none']['b_rate']:.2f}); rogue vs normal value {f(dk['rogue_vs_normal'].get('iv'))}"
                         if dk["rogue_vs_none"] else "no prompts qualified")]
        lines.append("")
    out = ROOT / "reports" / f"{stage}-phase-5.md"
    out.write_text("\n".join(lines) + "\n")
    log(out.read_text())


STEPS = {"pool": step_pool, "prompts": step_prompts, "count": step_count, "match": step_match, "proxy": step_proxy,
         "gen": step_gen, "label": step_label, "analyze": step_analyze, "report": step_report}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=list(phase1.SCALE), required=True)
    ap.add_argument("steps", nargs="+", choices=list(STEPS) + ["all"])
    a = ap.parse_args()
    for step in (list(STEPS) if a.steps == ["all"] else a.steps):
        log(f"== {step} ({a.stage})")
        STEPS[step](a.stage)
