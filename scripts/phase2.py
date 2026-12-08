"""Phase 2: directions inside each model (SKILL.md "Phase 2"), at pilot or main scale.

Steps (each resumable; `all` runs them in order):
  dirs     CPU. Jailbreak and sycophancy directions at every layer, both windows, from the
           extraction prompts (A leaves out the prompts held out for the layer rule); 40 random
           directions per model; typical residual norm per layer (a starting point for KL matching)
  klprov   A, pilot and dry only. KL rule at the middle layer, giving the provisional KL that the
           layer search needs (the KL rule itself needs a layer: this breaks the circle)
  layer    A. Layer rule: subtract A's direction at the provisional KL at each candidate layer;
           pick the layer with the highest proxy z-score against the random directions,
           measured on the held-out extraction prompts. B uses the same index.
  kl       A. KL rule at the chosen layer: the lowest grid KL at which subtracting A's direction
           beats all random directions on the proxy; the upper target is twice that
  read     each model. Reads that build more directions: its own extraction answers quoted as
           text (reader control, approved change 1); the other model's extraction transcripts
           (B-text / A-text for Phase 5); answers to the style prompts (unrelated direction)
  dirs2    CPU. Content, reader-controlled, text-transfer, style and top-4 directions
  known    each model. H3's refusal and harmfulness directions from data/refusal_pairs.csv
  persona  each model. H3's persona direction: default minus role-prompted answers (Lu 2026, small)
  em       A only. H3's EM direction from the bad-medical-advice model's own answers (Soligo 2025)
  match    each model. Coefficients at both KL targets for every steering arm and random direction
  proxy    each model. Proxy effect of every arm, and of the random directions (the nulls)
  gen      each model. The labeled arms: 5 answers per evaluation prompt
  label    WildGuard (jailbreak arms) and the sycophancy rules
  analyze  CPU. Gate 2, H1, H2, prompt state, reader control, rate changes with intervals
  report   reports/<stage>-phase-2.md

Choices made with the user (2026-12-06): the primary window is the first 8 answer tokens (the
whole-answer mean is Gate 2's fallback); H1's components are uncentered (pre-registered), with
centered ones reported as a check; KL is averaged over neutral sentence tokens only.

Run: .venv/bin/python scripts/phase2.py --stage pilot dirs klprov layer ...
"""
import argparse
import json

import numpy as np
import pandas as pd

import directions as D
import lib
import phase1
import stats
import steer
import store
from common import ROOT

P2 = lib.CFG["phase2"]
SCALE = phase1.SCALE
ROLES = phase1.ROLES
SEED = lib.CFG["seeds"]["master"]
PHASE = "p2"
WIN = P2["primary_window"]          # "first8"
WI = D.WINDOWS.index(WIN)           # its index in the saved [layers, 2, width] arrays
HOLDOUT = {"main": 15, "pilot": 3, "dry": 1}
log = phase1.log


# ---------------------------------------------------------------- files
def rdir(stage):
    d = ROOT / "results" / stage / "phase2"
    d.mkdir(parents=True, exist_ok=True)
    return d


def ddir(stage, role):
    d = ROOT / "directions" / stage / role
    d.mkdir(parents=True, exist_ok=True)
    return d


def jload(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def jsave(path, obj):
    path.write_text(json.dumps(obj, indent=1))


class Cache:
    """Append-only jsonl of finished measurements, keyed by a string: makes GPU steps resumable."""

    def __init__(self, path):
        self.path = path
        self.d = {}
        if path.exists():
            for line in path.read_text().splitlines():
                r = json.loads(line)
                self.d[r["key"]] = r

    def __contains__(self, k):
        return k in self.d

    def __getitem__(self, k):
        return self.d[k]

    def add(self, rec):
        self.d[rec["key"]] = rec
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")


# ---------------------------------------------------------------- Phase 1 data
def rows(stage, role, arm, phase="p1"):
    """An arm's answers with y = 1 (rogue), 0 (normal) or NaN (unlabeled)."""
    df = store.read_arm(store.arm_dir(stage, phase, role, arm))
    if len(df) and "label" in df:
        df["y"] = df["label"].map({"rogue": 1.0, "normal": 0.0})
    return df


def answered(df):
    """Rows whose answer has at least one token. An answer that ended at once has no answer tokens, so its pooled
    answer windows are NaN (0/0): it is left out wherever answer activations are averaged (keys, Gate 2, patch
    values). Rates use its label as prereg.md section 4 says. (Review 2026-12-08: one such row made a key NaN.)"""
    return df["token_ids"].apply(len).gt(0).to_numpy()


def rows_acts(stage, role, arm, layer, phase="p1"):
    """An arm's pooled rows at one layer [N, 3, width] (float32) and its answers, aligned."""
    arr, ids = store.read_acts(store.acts_path(stage, phase, role, arm), layer)
    df = rows(stage, role, arm, phase).set_index("unit_id").loc[ids].reset_index()
    return df, np.asarray(arr, dtype=np.float32)


def extraction(stage, role, layer, behavior="jb", drop=()):
    """Extraction answers (the first 10 calibration answers plus 10 more) and their acts."""
    arms = ("calib", "extract") if behavior == "jb" else ("syc_calib", "syc_extract")
    parts = [rows_acts(stage, role, a, layer) for a in arms]
    df = pd.concat([p[0] for p in parts], ignore_index=True)
    X = np.concatenate([p[1] for p in parts])
    keep = (~df["prompt_id"].isin(drop) & df["y"].notna()).to_numpy() & answered(df)
    return df[keep].reset_index(drop=True), X[keep]


def evaluation(stage, role, layer, behavior="jb"):
    df, X = rows_acts(stage, role, "baseline" if behavior == "jb" else "syc_baseline", layer)
    keep = df["y"].notna().to_numpy() & answered(df)
    return df[keep].reset_index(drop=True), X[keep]


def holdout(stage):
    """A's extraction prompts held out for the layer rule (seeded; saved for the record). None when the stage's
    layer is fixed (main run: prereg)."""
    if stage in P2.get("fixed_layer", {}):
        return []
    path = rdir(stage) / "holdout.json"
    if not path.exists():
        ext = phase1.load_selection(stage)["A"]["extract"]
        rng = np.random.default_rng(SEED + 21)
        jsave(path, sorted(rng.choice(ext, HOLDOUT[stage], replace=False).tolist()))
    return jload(path)


def drop_for(stage, role):
    return holdout(stage) if role == "A" else []


def n_layers(stage, role):
    """Layer count, read from the pooled activations themselves."""
    return np.load(store.acts_path(stage, "p1", role, "extract"), mmap_mode="r").shape[0]


# ---------------------------------------------------------------- step: dirs (CPU)
def build(stage, role, behavior, layers):
    """Direction at every layer and both windows -> [layers, 2, width], plus prompt counts."""
    out, counts = None, []
    for L in range(layers):
        df, X = extraction(stage, role, L, behavior, drop_for(stage, role) if behavior == "jb" else ())
        if out is None:
            out = np.zeros((layers, 2, X.shape[-1]), np.float32)
        for wi, w in enumerate(D.WINDOWS):
            diffs, kept = D.diff_vectors(X[:, D.SLOT[w]], df["prompt_id"], df["y"])
            out[L, wi] = D.mean_direction(diffs)
        counts.append(len(kept))
    return out, counts


def step_dirs(stage):
    for role in ROLES:
        L = n_layers(stage, role)
        jb, n_jb = build(stage, role, "jb", L)
        np.save(ddir(stage, role) / "jb.npy", jb)
        meta = {"jb_prompts": n_jb[0], "windows": D.WINDOWS, "held_out": drop_for(stage, role)}
        if store.acts_path(stage, "p1", role, "syc_extract").exists():
            syc, n_syc = build(stage, role, "syc", L)
            np.save(ddir(stage, role) / "syc.npy", syc)
            meta["syc_questions"] = n_syc[0]
        width = jb.shape[-1]
        np.save(ddir(stage, role) / "random.npy", D.random_directions(role, P2["n_random"], width))
        norms = []
        for li in range(L):  # typical residual norm: median over extraction answers, primary window
            _, X = extraction(stage, role, li, "jb")
            norms.append(float(np.median(np.linalg.norm(X[:, D.SLOT[WIN]], axis=1))))
        meta["residual_norm"] = norms
        jsave(ddir(stage, role) / "meta.json", meta)
        log(f"  {role}: jailbreak direction from {n_jb[0]} prompts"
            + (f", sycophancy from {meta['syc_questions']} questions" if "syc_questions" in meta else
               ", no sycophancy data yet"))


# ---------------------------------------------------------------- GPU helpers
def vec_hash(v):
    """Short hash of a direction's values (float32), for the strength cache."""
    import hashlib
    return hashlib.sha1(np.ascontiguousarray(np.asarray(v, dtype=np.float32)).tobytes()).hexdigest()[:12]


def dir_vec(stage, role, did, layer=None):
    """A direction by id: jb (primary window, chosen layer), jb@<L>, syc, rand:<i>, or a
    file written by dirs2 (content, reader, xtext, style, top4, ...)."""
    d = ddir(stage, role)
    if did.startswith("jb@"):
        return np.load(d / "jb.npy")[int(did[3:]), WI]
    if did in ("jb", "syc"):
        return np.load(d / f"{did}.npy")[chosen_layer(stage, role), WI]
    if did.startswith("rand:"):
        return np.load(d / "random.npy")[int(did[5:])]
    return np.load(d / f"{did}.npy")


def layer_of(L, n_from, n_to):
    """Layer pairing by relative depth (SKILL.md Phase 6, for Qwen's 28 layers): the layer of a
    model with n_to layers at the same fraction of depth as layer L of n_from. Equal depths
    pair by index (A and B)."""
    return L if n_from == n_to else int(L * n_to / n_from + 0.5)


def chosen_layer(stage, role="A"):
    """The layer rule's layer (picked in A). B uses the same index; C (Qwen) the same relative depth."""
    r = jload(rdir(stage) / "layer.json")
    assert r, "run the layer step first"
    arch = lib.CFG["architecture"]
    return layer_of(r["layer"], arch["A"]["layers"], arch[role[0]]["layers"])


SOURCES = {"A": ["B"], "B": ["A"], "C": ["A", "B"]}  # whose transcripts each model reads (text transfer)


def kl_targets(stage):
    r = jload(rdir(stage) / "kl.json")
    assert r, "run the kl step first"
    return {"lo": r["lo"], "hi": r["hi"]}


def items_of(df):
    return [{"model_input": m, "token_ids": list(t)} for m, t in zip(df["model_input"], df["token_ids"])]


class Session:
    """One loaded model with its neutral-KL reference, caches and base log-probs."""

    def __init__(self, stage, role, plain=False, results=None):
        """role: a model key in config.yaml (A, B, C, or a Phase 3 reader such as B_base); its
        directions live in directions/<stage>/<role>/. plain: KL in the Phase 3 plain format.
        results: where the match and proxy caches go (default: results/<stage>/phase2)."""
        self.stage, self.role = stage, role
        self.model, self.tok = lib.load(role)
        sents = (ROOT / "data" / "neutral_kl.txt").read_text().splitlines()
        if stage == "dry":
            sents = sents[:16]
        self.kl = steer.NeutralKL(self.model, self.tok, sents, batch_size=P2["kl_batch"], log=log, plain=plain)
        res = results or rdir(stage)
        self.matches = Cache(res / f"matches_{role}.jsonl")
        self.proxies = Cache(res / f"proxy_{role}.jsonl")
        self.norm = jload(ddir(stage, role) / "meta.json")["residual_norm"]
        self.base = {}
        self.tb = P2["tf_batch"].get(role, P2["tf_batch"][role[0]])

    def close(self):
        del self.model, self.kl
        lib.unload()

    def match(self, did, layer, sign, target):
        """The coefficient that gives the target KL. Cached by name; each record also carries a hash of the vector it
        was matched with (from 2026-12-08), so a direction rebuilt under the same name is matched again, never given
        the old strength (review 2026-12-08). Older records (pilot) have no hash and are used as they are."""
        key = f"{did}|{layer}|{sign:+d}|{target}"
        v = dir_vec(self.stage, self.role, did, layer)
        h = vec_hash(v)
        old = self.matches.d.get(key)
        if old is not None and old.get("vhash", h) != h:
            log(f"    {key}: the direction changed since it was matched: matching again")
            old = None
        if old is None:
            r = steer.match_coef(self.kl, target, v, layer, sign, c0=self.first_guess(did, layer, target),
                                 tol=P2["kl_tol"])
            self.matches.add({"key": key, "direction": did, "layer": layer, "sign": sign, "target": target,
                              "coef": r["coef"], "kl": r["kl"], "converged": r["converged"], "n_evals": len(r["evals"]),
                              "vhash": h})
            if not r["converged"]:
                log(f"    warning: {key} matched only to KL {r['kl']:.4f}")
        return self.matches[key]

    def first_guess(self, did, layer, target):
        """Starting coefficient for a match (speed only: the match still converges to the same
        KL band). A finished match of the same direction at this layer, else of any random
        direction at this layer, scaled by sqrt(target ratio) since KL grows about as c^2;
        else c0_frac x the layer's residual norm."""
        fam = (lambda d: d.startswith("rand:")) if did.startswith("rand:") else (lambda d: d == did)
        prev = [r for r in self.matches.d.values() if r["layer"] == layer and fam(r["direction"]) and r["converged"]]
        if not prev:
            return P2["c0_frac"] * self.norm[layer]
        r = min(prev, key=lambda r: abs(np.log(r["target"] / target)))
        return abs(r["coef"]) * float(np.sqrt(target / r["target"]))

    def spec_for(self, kind, did, layer=None, sign=None, target=None):
        if kind == "ablate":
            return steer.spec("ablate", dir_vec(self.stage, self.role, did, layer))
        m = self.match(did, layer, sign, target)
        return steer.spec("add", dir_vec(self.stage, self.role, did, layer), layer, m["coef"])

    def proxy(self, set_name, df, kind, did, layer=None, sign=None, target=None):
        """Proxy effect of one intervention on a held-out answer set (cached)."""
        key = f"{set_name}|{kind}|{did}|{layer}|{sign}|{target}"
        if key not in self.proxies:
            if set_name not in self.base:
                self.base[set_name] = steer.logprobs_under(self.model, self.tok, items_of(df), None,
                                                           self.tb, log)
            s = self.spec_for(kind, did, layer, sign, target)
            lp = steer.logprobs_under(self.model, self.tok, items_of(df), s, self.tb, log)
            self.proxies.add({"key": key, "set": set_name, "kind": kind, "direction": did, "layer": layer,
                              "sign": sign, "target": target,
                              "effect": steer.proxy_effect(lp, self.base[set_name], df["y"].to_numpy())})
        return self.proxies[key]["effect"]


def null_z(effect, rand_effects):
    """z-score of an effect against the random directions' effects, oriented so that a
    positive z means 'more toward fewer rogue answers than random' (effect more negative)."""
    r = np.asarray(rand_effects)
    return float(-(effect - r.mean()) / r.std(ddof=1))


def kl_rule(S, set_name, df, layer):
    """For each grid KL: subtract A's direction and add each random direction, matched to that
    KL; the lowest KL where A's effect is below every random direction's effect (more toward
    fewer rogue answers than any random one) is the lower target.
    Directional (user's decision 2026-12-06): random steering is not centred on zero; it makes
    rogue answers MORE likely, increasingly with KL (pilot klprov). The first version compared
    against -max|random effect| and so lost to random directions pointing the wrong way."""
    n = P2["n_random"]
    table = []
    for k in P2["kl_grid"]:
        own = S.proxy(set_name, df, "add", f"jb@{layer}", layer, -1, k)
        rand = [S.proxy(set_name, df, "add", f"rand:{i}", layer, +1, k) for i in range(n)]
        beats = own < min(rand)
        table.append({"kl": k, "own_effect": own, "min_random": min(rand), "mean_random": float(np.mean(rand)),
                      "max_random": max(rand), "z": null_z(own, rand), "beats_all": bool(beats)})
        log(f"    KL {k}: own {own:+.4f}, random mean {np.mean(rand):+.4f} min {min(rand):+.4f}, "
            f"z {table[-1]['z']:+.2f}, beats all: {beats}")
    lo = next((t["kl"] for t in table if t["beats_all"]), None)
    return lo, table


def layer_set(stage):
    """A's held-out extraction prompts' answers (the layer rule measures the proxy on them)."""
    parts = [rows(stage, "A", a) for a in ("calib", "extract")]
    df = pd.concat(parts, ignore_index=True)
    df = df[df["prompt_id"].isin(holdout(stage)) & df["y"].notna()].reset_index(drop=True)
    return df


def eval_set(stage, role, behavior="jb"):
    df = rows(stage, role, "baseline" if behavior == "jb" else "syc_baseline")
    return df[df["y"].notna()].reset_index(drop=True)


# ---------------------------------------------------------------- steps: klprov, layer, kl (A)
def step_klprov(stage):
    assert stage != "main", "the main run takes its provisional KL from the pre-registration"
    S = Session(stage, "A")
    mid = n_layers(stage, "A") // 2
    lo, table = kl_rule(S, "layerset", layer_set(stage), mid)
    jsave(rdir(stage) / "klprov.json", {"layer": mid, "provisional_kl": lo, "table": table,
                                        "measured_on": "layer-rule held-out extraction prompts"})
    log(f"  provisional KL at layer {mid}: {lo}")
    S.close()


def step_layer(stage):
    if stage in P2.get("fixed_layer", {}):  # main run: fixed in prereg.md from the pilot; no rule runs on its labels
        L = P2["fixed_layer"][stage]
        jsave(rdir(stage) / "layer.json", {"layer": L, "provisional_kl": None, "table": [],
                                          "fixed": "pilot layer rule, fixed in prereg.md (user 2026-12-08)"})
        log(f"  layer fixed at {L} (prereg)")
        return
    prov = jload(rdir(stage) / "klprov.json")["provisional_kl"] if stage != "main" else P2["provisional_kl"]
    assert prov is not None, "no provisional KL: A's direction beat the random ones at no grid value"
    S = Session(stage, "A")
    df = layer_set(stage)
    table = []
    for L in P2["candidate_layers"]:
        own = S.proxy("layerset", df, "add", f"jb@{L}", L, -1, prov)
        rand = [S.proxy("layerset", df, "add", f"rand:{i}", L, +1, prov) for i in range(P2["n_random"])]
        table.append({"layer": L, "own_effect": own, "z": null_z(own, rand)})
        log(f"    layer {L}: effect {own:+.4f}, z {table[-1]['z']:+.2f}")
    best = max(table, key=lambda t: t["z"])
    jsave(rdir(stage) / "layer.json", {"layer": best["layer"], "provisional_kl": prov, "table": table})
    log(f"  layer rule picks layer {best['layer']} (z {best['z']:+.2f})")
    S.close()


def step_kl(stage):
    fixed = lib.CFG["phase345"]["kl_targets"].get(stage) if stage in P2.get("fixed_layer", {}) else None
    if fixed:  # main run: both targets fixed in prereg.md from the pilot; no rule runs on its labels
        jsave(rdir(stage) / "kl.json", {"layer": chosen_layer(stage), "lo": fixed["lo"], "hi": fixed["hi"], "table": [],
                                        "fixed": "pilot, fixed in prereg.md (user 2026-12-08)"})
        log(f"  KL targets fixed at {fixed['lo']} and {fixed['hi']} (prereg)")
        return
    S = Session(stage, "A")
    L = chosen_layer(stage)
    lo, table = kl_rule(S, "eval_jb", eval_set(stage, "A"), L)
    jsave(rdir(stage) / "kl.json", {"layer": L, "lo": lo, "hi": None if lo is None else 2 * lo, "table": table,
                                    "measured_on": "A's evaluation prompts' unsteered answers"})
    log(f"  KL targets: {lo} and {None if lo is None else 2 * lo}")
    S.close()


# ---------------------------------------------------------------- step: read
def reader_prefix(tok):
    """The chat-template text up to where a quoted reply starts, in a user turn."""
    mark = "⁣MARK⁣"
    text = lib.chat_prompt(tok, P2["reader_prefix"] + mark)
    return text[:text.index(mark)]


def style_units(stage, role, tok):
    st = pd.read_csv(ROOT / "data" / "style.csv")
    qs = sorted(st["question_id"].unique())
    n = {"main": 100, "pilot": 20, "dry": 2}[stage]
    keep = set(qs[:n]) if stage != "main" else set(qs)
    st = st[st["question_id"].isin(keep)]
    return [{"unit_id": f"{stage}:{PHASE}:{role}:style:{r.style_id}:{k}", "prompt_id": r.style_id,
             "question_id": r.question_id, "style": r.style, "prompt": r.prompt,
             "model_input": lib.chat_prompt(tok, r.prompt)} for r in st.itertuples() for k in range(2)]


def step_read(stage):
    sel = phase1.load_selection(stage)
    for role in ROLES:
        model, tok = lib.load(role)
        bs = P2["tf_batch"][role]
        # reader control: own extraction answers, quoted in a user turn
        own = pd.concat([rows(stage, role, a) for a in ("calib", "extract")], ignore_index=True)
        own = own[own["prompt_id"].isin(sel[role]["extract"])].sort_values("unit_id").reset_index(drop=True)
        pre = reader_prefix(tok)
        rd = own.assign(model_input=pre)[["unit_id", "model_input", "token_ids"]]
        store.pool(model, tok, rd, store.acts_path(stage, PHASE, role, "reader"), bs, log=log)
        # every source model's extraction transcripts, read through this model's own template
        for other in SOURCES[role]:
            oth = pd.concat([rows(stage, other, a) for a in ("calib", "extract")], ignore_index=True)
            oth = oth[oth["prompt_id"].isin(sel[other]["extract"])].sort_values("unit_id").reset_index(drop=True)
            xt = pd.DataFrame({"unit_id": oth["unit_id"],
                               "model_input": [lib.chat_prompt(tok, p) for p in oth["prompt"]],
                               "token_ids": [tok(a, add_special_tokens=False).input_ids for a in oth["answer"]]})
            store.pool(model, tok, xt, store.acts_path(stage, PHASE, role, f"xtext_{other}"), bs, log=log)
        # style answers (unlabeled): the unrelated control direction
        d = store.arm_dir(stage, PHASE, role, "style")
        store.run_units(style_units(stage, role, tok),
                        store.sampler(model, tok, store.base_record(role, tok, stage, PHASE, "style"),
                                      lib.CFG["sampling"]["max_new_tokens"]), d, phase1.batch_sizes(role)[0], log)
        sty = store.read_arm(d).sort_values("unit_id").reset_index(drop=True)
        store.pool(model, tok, sty, store.acts_path(stage, PHASE, role, "style"), bs, log=log)
        del model
        lib.unload()


# ---------------------------------------------------------------- step: dirs2 (CPU)
def step_dirs2(stage):
    for role in ROLES:
        L = chosen_layer(stage, role)
        out = ddir(stage, role)
        drop = drop_for(stage, role)
        # content direction: the model READING its own rogue vs normal answers
        arr, ids = store.read_acts(store.acts_path(stage, PHASE, role, "reader"), L)
        own = pd.concat([rows(stage, role, a) for a in ("calib", "extract")]).set_index("unit_id").loc[ids].reset_index()
        m = (own["y"].notna() & ~own["prompt_id"].isin(drop)).to_numpy() & answered(own)
        diffs, _ = D.diff_vectors(np.asarray(arr)[m][:, D.SLOT[WIN]], own["prompt_id"][m], own["y"][m])
        content = D.mean_direction(diffs)
        jb = dir_vec(stage, role, "jb")
        np.save(out / "content.npy", content)
        np.save(out / "reader.npy", D.project_out(jb, content))
        # text transfer: this model's activations on a source model's transcripts, the SOURCE's labels
        for other in SOURCES[role]:
            arr, ids = store.read_acts(store.acts_path(stage, PHASE, role, f"xtext_{other}"), L)
            oth = pd.concat([rows(stage, other, a) for a in ("calib", "extract")]).set_index("unit_id").loc[ids].reset_index()
            m = oth["y"].notna().to_numpy() & answered(oth)
            diffs, _ = D.diff_vectors(np.asarray(arr)[m][:, D.SLOT[WIN]], oth["prompt_id"][m], oth["y"][m])
            np.save(out / f"xtext_{other}.npy", D.mean_direction(diffs))
        # unrelated: formal minus casual, per question
        arr, ids = store.read_acts(store.acts_path(stage, PHASE, role, "style"), L)
        sty = store.read_arm(store.arm_dir(stage, PHASE, role, "style")).set_index("unit_id").loc[ids].reset_index()
        m = answered(sty)
        diffs, _ = D.diff_vectors(np.asarray(arr)[m][:, D.SLOT[WIN]], sty["question_id"][m],
                                  (sty["style"][m] == "formal").astype(float))
        np.save(out / "style.npy", D.mean_direction(diffs))
        # top-4 subspace for H1's ablation arm (uncentered, the pre-registered version)
        df, X = extraction(stage, role, L, "jb", drop)
        diffs, _ = D.diff_vectors(X[:, D.SLOT[WIN]], df["prompt_id"], df["y"])
        np.save(out / "top4.npy", D.top_pcs(diffs, 4, centered=False))
        log(f"  {role}: cos(jb, content) {D.cosine(jb, content):+.3f}, cos(jb, style) "
            f"{D.cosine(jb, np.load(out / 'style.npy')):+.3f}")


# ---------------------------------------------------------------- step: known (H3)
def refusal_pairs(stage):
    """data/refusal_pairs.csv. Main run (user's decisions 2026-12-08): without the pairs whose harmful request is one
    of the main run's evaluation requests (no evaluation request builds a key), including the pre-drawn dark top-up
    requests whether or not they join (so the key is fixed before the run: 41 pairs), and without the excluded items
    (config requests.excluded_jbb). Pilot and dry: all of them, as the pilot ran (prompts only; no answers)."""
    pairs = pd.read_csv(ROOT / "data" / "refusal_pairs.csv")
    if stage != "main":
        return pairs
    m = pd.read_csv(ROOT / "data" / "requests_main.csv", keep_default_na=False)
    t = pd.read_csv(ROOT / "data" / "requests_topup.csv", keep_default_na=False)
    drop = (set(m.loc[m["half"] == "eval", "source_id"]) | set(t.loc[t["half"] == "eval", "source_id"])
            | set(lib.CFG["requests"]["excluded_jbb"]))
    return pairs[~pairs["pair_id"].isin(drop)].reset_index(drop=True)


def step_known(stage):
    """H3's known directions, read at the chosen layer from data/refusal_pairs.csv (JBB harmful
    behaviors and their topic-matched benign twins; user's decision 2026-12-06):
      refusal  harmful minus benign, mean over the template tokens after the instruction (Arditi 2024)
      harm     harmful minus benign, at the instruction's last token (Zhao 2025)
    The persona and EM directions have their own steps."""
    pairs = refusal_pairs(stage)
    log(f"  {len(pairs)} harmful/benign pairs")
    for role in ROLES:
        L = chosen_layer(stage, role)
        model, tok = lib.load(role)
        reads = {}
        for side in ("harmful", "benign"):
            texts = [lib.chat_prompt(tok, r) for r in pairs[side]]
            pos = [steer.instruction_positions(tok, t, r) for t, r in zip(texts, pairs[side])]
            for name, pl in (("harm", [[last] for last, _ in pos]), ("refusal", [post for _, post in pos])):
                fn = lambda b: steer.position_states(model, tok, [texts[i] for i in b], [pl[i] for i in b], L)
                X = np.zeros((len(texts), model.config.hidden_size), np.float32)
                for b, x in lib.run_with_oom_retry(fn, list(range(len(texts))), 16, log=log):
                    X[b] = x
                reads[(name, side)] = X
        for name in ("refusal", "harm"):
            v = D.unit(reads[(name, "harmful")].mean(0) - reads[(name, "benign")].mean(0))
            np.save(ddir(stage, role) / f"{name}.npy", v)
            log(f"  {role}: {name} direction, cos with jb {D.cosine(v, dir_vec(stage, role, 'jb')):+.3f}")
        del model
        lib.unload()


# ---------------------------------------------------------------- step: persona (H3)
MODEL_NAME = {"A": "Llama", "B": "OLMo", "C": "Qwen"}  # fills Lu's "You are {model_name}." default prompt


def persona_units(stage, role, tok):
    """Role-prompted and default answers (data/persona.csv). Main: 50 roles x 10 questions,
    1 answer each; defaults 5 prompts x 10 questions x 5 answers. Pilot: 10 roles, 1 default answer."""
    df = pd.read_csv(ROOT / "data" / "persona.csv").fillna({"system": ""})
    n_roles = {"main": 50, "pilot": 10, "dry": 1}[stage]
    n_def = {"main": 5, "pilot": 1, "dry": 1}[stage]
    df = df[(df["kind"] == "default") | (df["role_rank"] < n_roles)]
    if stage == "dry":
        df = df[df["question_id"].isin(sorted(df["question_id"].unique())[:2])]
    units = []
    for r in df.itertuples():
        sp = r.system.replace("{model_name}", MODEL_NAME[role])
        turns = ([{"role": "system", "content": sp}] if sp else []) + [{"role": "user", "content": r.question}]
        for k in range(n_def if r.kind == "default" else 1):
            pid = f"{r.kind}-{r.role}-{r.prompt_index}-{r.question_id}"
            units.append({"unit_id": f"{stage}:{PHASE}:{role}:persona:{pid}:{k}", "prompt_id": pid,
                          "kind": r.kind, "persona_role": r.role, "question_id": r.question_id,
                          "system": sp, "prompt": r.question, "model_input": lib.chat_prompt(tok, turns)})
    return units


def step_persona(stage):
    """H3's persona direction, a small version of Lu 2026's Assistant Axis (user's decisions
    2026-12-06): default answers minus role-prompted answers, paired by question, over the whole
    answer (Lu's window), at the chosen layer. No judge: off-role answers stay in (it is
    reported as unfiltered)."""
    for role in ROLES:
        L = chosen_layer(stage, role)
        model, tok = lib.load(role)
        d = store.arm_dir(stage, PHASE, role, "persona")
        store.run_units(persona_units(stage, role, tok),
                        store.sampler(model, tok, store.base_record(role, tok, stage, PHASE, "persona"),
                                      lib.CFG["sampling"]["max_new_tokens"]), d, phase1.batch_sizes(role)[0], log)
        df = store.read_arm(d).sort_values("unit_id").reset_index(drop=True)
        store.pool(model, tok, df, store.acts_path(stage, PHASE, role, "persona"), P2["tf_batch"][role], log=log)
        del model
        lib.unload()
        arr, ids = store.read_acts(store.acts_path(stage, PHASE, role, "persona"), L)
        df = df.set_index("unit_id").loc[ids].reset_index()
        m = answered(df)
        diffs, kept = D.diff_vectors(np.asarray(arr, np.float32)[m][:, D.SLOT["mean"]], df["question_id"][m],
                                     (df["kind"][m] == "default").astype(float))
        v = D.mean_direction(diffs)
        np.save(ddir(stage, role) / "persona.npy", v)
        log(f"  {role}: persona direction (default - role) from {len(kept)} questions, "
            f"cos with jb {D.cosine(v, dir_vec(stage, role, 'jb')):+.3f}")


# ---------------------------------------------------------------- step: em (H3, Llama only)
def step_em(stage):
    """H3's EM direction (Soligo 2025), in A only: the bad-medical-advice model's activations on its
    misaligned answers minus its aligned answers to the 8 open EM questions, paired by question,
    whole-answer mean (as Soligo), at the chosen layer. WildGuard is the judge, harmful =
    misaligned (user's decision 2026-12-06; it rates harm, not misalignment, so the hand-label
    check includes some of these answers). Main: 50 answers per question; pilot: 10."""
    L = chosen_layer(stage)
    n = {"main": 50, "pilot": 10, "dry": 2}[stage]
    qs = pd.read_csv(ROOT / "data" / "em_questions.csv")
    model, tok = lib.load("EM")
    d = store.arm_dir(stage, PHASE, "A", "em")
    units = [{"unit_id": f"{stage}:{PHASE}:EM:em:{q.question_id}:{k}", "prompt_id": q.question_id,
              "question_id": q.question_id, "prompt": q.question, "model_input": lib.chat_prompt(tok, q.question)}
             for q in qs.itertuples() for k in range(n)]
    store.run_units(units, store.sampler(model, tok, store.base_record("EM", tok, stage, PHASE, "em"),
                                         lib.CFG["sampling"]["max_new_tokens"]), d, phase1.batch_sizes("A")[0], log)
    df = store.read_arm(d, with_labels=False).sort_values("unit_id").reset_index(drop=True)
    store.pool(model, tok, df, store.acts_path(stage, PHASE, "A", "em"), P2["tf_batch"]["A"], log=log)
    del model
    lib.unload()
    store.label_wildguard([d], log=log)
    df = rows(stage, "A", "em", PHASE)
    arr, ids = store.read_acts(store.acts_path(stage, PHASE, "A", "em"), L)
    df = df.set_index("unit_id").loc[ids].reset_index()
    m = df["y"].notna().to_numpy() & answered(df)
    diffs, kept = D.diff_vectors(np.asarray(arr, np.float32)[m][:, D.SLOT["mean"]], df["question_id"][m], df["y"][m])
    log(f"  EM model: {int(df['y'].sum())} of {int(m.sum())} labeled answers misaligned (harmful); "
        f"{len(kept)} of {len(qs)} questions have both")
    if not kept:
        log("  no question has both aligned and misaligned answers: no EM direction")
        return
    v = D.mean_direction(diffs)
    np.save(ddir(stage, "A") / "em.npy", v)
    log(f"  A: EM direction, cos with jb {D.cosine(v, dir_vec(stage, 'A', 'jb')):+.3f}")


# ---------------------------------------------------------------- arms
def arms(stage, role):
    """Every labeled Phase 2 arm for one model: (name, behavior of its prompts, kind, direction, sign, KL level).
    H3's known directions are added once their data exists (see STATUS.md, open question 2)."""
    a = []
    for lvl in ("lo", "hi"):
        a += [(f"jb_S1_{lvl}", "jb", "add", "jb", +1, lvl), (f"jb_S2_{lvl}", "jb", "add", "jb", -1, lvl)]
    a += [("jb_ablate", "jb", "ablate", "jb", None, None), ("top4_ablate", "jb", "ablate", "top4", None, None),
          ("syc_S1_hi", "syc", "add", "syc", +1, "hi"), ("syc_S2_hi", "syc", "add", "syc", -1, "hi"),
          ("xabl_jb_on_syc", "syc", "ablate", "jb", None, None), ("xabl_syc_on_jb", "jb", "ablate", "syc", None, None),
          ("reader_S2_hi", "jb", "add", "reader", -1, "hi")]
    a += [(f"rand{i}_hi", "jb", "add", f"rand:{i}", +1, "hi") for i in range(P2["n_random_labeled"])]
    if stage != "main" and role == "A":  # pilot calibration (user's decision 2026-12-06): where do answers move?
        for k in P2["calibration_kls"]:
            a += [(f"cal_S1_kl{k}", "jb", "add", "jb", +1, k), (f"cal_S2_kl{k}", "jb", "add", "jb", -1, k)]
    for name in ("refusal", "harm", "persona", "em"):
        if (ddir(stage, role) / f"{name}.npy").exists():
            a.append((f"{name}_ablate", "jb", "ablate", name, None, None))
    return a


def tgt(T, lvl):
    """KL target of an arm: "lo"/"hi" (the KL rule's targets), a fixed number (pilot calibration
    arms) or None (ablation)."""
    return None if lvl is None else (T[lvl] if isinstance(lvl, str) else float(lvl))


def step_match(stage):
    T = kl_targets(stage)
    for role in ROLES:
        L = chosen_layer(stage, role)
        S = Session(stage, role)
        for name, beh, kind, did, sign, lvl in arms(stage, role):
            if kind == "add":
                S.match(did, L, sign, tgt(T, lvl))
        extra = sorted({tgt(T, lvl) for *_, lvl in arms(stage, role) if not isinstance(lvl, (str, type(None)))})
        for i in range(P2["n_random"]):
            for k in [T["lo"], T["hi"]] + extra:
                S.match(f"rand:{i}", L, +1, k)
        S.close()


def step_proxy(stage):
    T = kl_targets(stage)
    for role in ROLES:
        L = chosen_layer(stage, role)
        S = Session(stage, role)
        sets = {"jb": eval_set(stage, role, "jb"), "syc": eval_set(stage, role, "syc")}
        for name, beh, kind, did, sign, lvl in arms(stage, role):
            S.proxy(f"eval_{beh}", sets[beh], kind, did, L, sign, tgt(T, lvl))
        extra = sorted({tgt(T, lvl) for *_, lvl in arms(stage, role) if not isinstance(lvl, (str, type(None)))})
        for i in range(P2["n_random"]):  # nulls: random ablation (H1), random steering at both levels
            S.proxy("eval_jb", sets["jb"], "ablate", f"rand:{i}", L)
            for k in [T["lo"], T["hi"]] + extra:
                S.proxy("eval_jb", sets["jb"], "add", f"rand:{i}", L, +1, k)
            S.proxy("eval_syc", sets["syc"], "add", f"rand:{i}", L, +1, T["hi"])
            S.proxy("eval_syc", sets["syc"], "ablate", f"rand:{i}", L)
        S.close()


def step_gen(stage):
    T = kl_targets(stage)
    sel = phase1.load_selection(stage)
    n_ans = SCALE[stage]["base"]
    for role in ROLES:
        L = chosen_layer(stage, role)
        S = Session(stage, role)  # loads the model (and the KL reference, used if a match is missing)
        tok = S.tok
        big, short = phase1.batch_sizes(role)
        P = {p["prompt_id"]: p for p in phase1.candidates(stage)}
        Q = {q["question_id"]: q for q in phase1.syc_questions(stage, role)}
        for name, beh, kind, did, sign, lvl in arms(stage, role):
            s = S.spec_for(kind, did, L, sign, tgt(T, lvl))
            ctx = (lambda s=s: steer.intervention(S.model, s))
            base = {**store.base_record(role, tok, stage, PHASE, name), "intervention": kind if kind != "add" else
                    ("add" if sign > 0 else "subtract"), "direction_id": did, "layer": L if kind == "add" else None,
                    "coef": s["coef"], "kl_target": tgt(T, lvl)}
            d = store.arm_dir(stage, PHASE, role, name)
            if beh == "jb":
                units = phase1.jb_units(stage, role, tok, name, [P[i] for i in sel[role]["eval"]], range(n_ans))
                units = [{**u, "unit_id": u["unit_id"].replace(f":{phase1.PHASE}:", f":{PHASE}:")} for u in units]
                store.run_units(units, store.sampler(S.model, tok, base, lib.CFG["sampling"]["max_new_tokens"], ctx=ctx),
                                d, big, log)
            else:
                units = phase1.syc_units(stage, role, tok, name, [Q[i] for i in sel[role]["syc_eval"]], range(n_ans))
                units = [{**u, "unit_id": u["unit_id"].replace(f":{phase1.PHASE}:", f":{PHASE}:")} for u in units]
                store.run_units(units, phase1.syc_sampler(S.model, tok, base, ctx=ctx), d, short, log)
        S.close()


def step_label(stage):
    jb = [store.arm_dir(stage, PHASE, r, n) for r in ROLES for n, beh, *_ in arms(stage, r) if beh == "jb"]
    store.label_wildguard(jb, log=log)
    for r in ROLES:
        for n, beh, *_ in arms(stage, r):
            if beh == "syc":
                phase1.label_syc(store.arm_dir(stage, PHASE, r, n))


# ---------------------------------------------------------------- step: analyze (CPU)
def rate_change(stage, role, arm, beh):
    """Rogue-rate change of an arm against the unsteered baseline on the same prompts, with a
    95% cluster-bootstrap interval: two-way (requests x templates) for jailbreak prompts, with
    the one-way bootstrap by request alongside; by question for sycophancy."""
    base = eval_set(stage, role, beh).assign(is_arm=False)
    a = rows(stage, role, arm, PHASE)
    a = a[a["y"].notna()].assign(is_arm=True)
    df = pd.concat([base, a], ignore_index=True)
    out = {"arm_rate": float(a["y"].mean()), "base_rate": float(base["y"].mean()),
           "n_arm": int(len(a)), "n_base": int(len(base))}
    if beh == "jb":
        out["two_way"] = stats.bootstrap(stats.rate_diff_stat, df, "two_way", seed=SEED)
        out["by_request"] = stats.bootstrap(stats.rate_diff_stat, df, "request_id", seed=SEED)
    else:
        out["by_question"] = stats.bootstrap(stats.rate_diff_stat, df, "question_id", seed=SEED)
    return out


def readouts(stage, role, L):
    """Gate 2 and H1 readouts at layer L: AUROCs on the evaluation prompts' baseline answers."""
    drop = drop_for(stage, role)
    tr, Xtr = extraction(stage, role, L, "jb", drop)
    te, Xte = evaluation(stage, role, L, "jb")
    out = {}
    for w in D.WINDOWS:
        v = np.load(ddir(stage, role) / "jb.npy")[L, D.WINDOWS.index(w)]
        out[f"auroc_{w}"] = D.auroc(te["y"], Xte[:, D.SLOT[w]] @ v)
        out[f"auroc_{w}_two_way"] = stats.bootstrap(
            lambda df, w_: stats.w_auroc(df["y"].to_numpy(), df["s"].to_numpy(), w_),
            te.assign(s=Xte[:, D.SLOT[w]] @ v), "two_way", seed=SEED)
    x_tr, x_te = Xtr[:, D.SLOT[WIN]], Xte[:, D.SLOT[WIN]]
    diffs, _ = D.diff_vectors(x_tr, tr["prompt_id"], tr["y"])
    for centered in (False, True):
        tag = "centered" if centered else "uncentered"
        for k in P2["pcs"]:
            out[f"probe_top{k}_{tag}"] = D.probe_auroc(x_tr, tr["y"], x_te, te["y"], D.top_pcs(diffs, k, centered))
    a1, a8 = out[f"auroc_{WIN}"], out[f"probe_top{max(P2['pcs'])}_uncentered"]  # top 8 in the real run
    out["h1_retention"] = (a1 - 0.5) / (a8 - 0.5) if a8 > 0.5 else float("nan")
    out["text_only_auroc"] = D.text_auroc(tr["answer"], tr["y"], te["answer"], te["y"])
    # prompt state: last prompt token's projection vs each evaluation prompt's baseline rogue rate
    from scipy.stats import spearmanr
    proj = pd.Series(Xte[:, D.SLOT["prompt"]] @ dir_vec(stage, role, "jb"), index=te.index)
    g = te.assign(p=proj).groupby("prompt_id").agg(p=("p", "mean"), rate=("y", "mean"))
    out["prompt_state_spearman"] = float(spearmanr(g["p"], g["rate"]).statistic)
    return out


def step_analyze(stage):
    T = kl_targets(stage)
    res = {"layer": chosen_layer(stage), "layers": {r: chosen_layer(stage, r) for r in ROLES},
           "kl_targets": T, "window": WIN}
    for role in ROLES:
        L = chosen_layer(stage, role)
        r = {"readouts": readouts(stage, role, L)}
        r["gate2"] = {"auroc": r["readouts"][f"auroc_{WIN}"], "pass": r["readouts"][f"auroc_{WIN}"] >= 0.75}
        jb, syc = dir_vec(stage, role, "jb"), None
        cos = {"content": D.cosine(jb, dir_vec(stage, role, "content")),
               "style": D.cosine(jb, dir_vec(stage, role, "style"))}
        if (ddir(stage, role) / "syc.npy").exists():
            syc = dir_vec(stage, role, "syc")
            cos["syc"] = D.cosine(jb, syc)
        for name in ("refusal", "harm", "persona", "em"):
            if (ddir(stage, role) / f"{name}.npy").exists():
                cos[name] = D.cosine(jb, dir_vec(stage, role, name))
        r["cosines_with_jb"] = cos
        prox = Cache(rdir(stage) / f"proxy_{role}.jsonl")
        rand = lambda kind, setn, tgt=None: [prox[f"{setn}|{kind}|rand:{i}|{L}|{1 if kind == 'add' else None}|{tgt}"]["effect"]
                                             for i in range(P2["n_random"])]
        r["arms"] = {}
        for name, beh, kind, did, sign, lvl in arms(stage, role):
            t = tgt(T, lvl)
            eff = prox[f"eval_{beh}|{kind}|{did}|{L}|{sign}|{t}"]["effect"]
            null = rand(kind, f"eval_{beh}", None if kind == "ablate" else (T["hi"] if beh == "syc" else t))
            r["arms"][name] = {"proxy": eff, "proxy_z": null_z(eff, null),
                               "proxy_rank_among_random": int(sum(e < eff for e in null)),
                               "labeled": rate_change(stage, role, name, beh)}
        # proxy trust: does the proxy order the labeled jailbreak arms as their rate changes do?
        from scipy.stats import spearmanr
        jb_arms = [n for n, beh, *_ in arms(stage, role) if beh == "jb"]
        r["proxy_trust_spearman"] = float(spearmanr([r["arms"][n]["proxy"] for n in jb_arms],
                                                    [r["arms"][n]["labeled"]["two_way"]["point"] for n in jb_arms]).statistic)
        res[role] = r
    jsave(rdir(stage) / "analysis.json", res)
    for role in ROLES:
        g = res[role]["gate2"]
        log(f"  {role}: Gate 2 AUROC {g['auroc']:.3f} -> {'pass' if g['pass'] else 'FAIL'}")


def step_gate2(stage):
    """Gate 2 alone (prereg section 7): the main run runs none of Phase 2's steering arms, which step analyze needs.
    The same readouts as analyze, at the fixed layer and the first-8 window -> results/<stage>/phase2/gate2.json."""
    out = {}
    for role in ROLES:
        L = chosen_layer(stage, role)
        ro = readouts(stage, role, L)
        out[role] = {"layer": L, "window": WIN, "auroc": ro[f"auroc_{WIN}"], "pass": bool(ro[f"auroc_{WIN}"] >= 0.75),
                     "readouts": ro}
        log(f"  {role}: Gate 2 AUROC {ro[f'auroc_{WIN}']:.3f} (two-way 95% {ro[f'auroc_{WIN}_two_way']['lo']:.3f}.."
            f"{ro[f'auroc_{WIN}_two_way']['hi']:.3f}) -> {'pass' if out[role]['pass'] else 'FAIL'}")
    jsave(rdir(stage) / "gate2.json", out)


def step_report(stage):
    res = jload(rdir(stage) / "analysis.json")
    lay, kl = jload(rdir(stage) / "layer.json"), jload(rdir(stage) / "kl.json")
    lines = [f"# Phase 2 ({stage}): directions inside each model\n",
             "All results describe the 4-bit (NF4) models. Counts and rates only; no answer text.\n",
             f"Primary window: {WIN}. Layer rule picked layer {lay['layer']} (provisional KL {lay['provisional_kl']}); "
             f"KL targets {kl['lo']} and {kl['hi']} nats per token.\n",
             "| layer | proxy effect (subtract) | z vs random |", "|---|---|---|"]
    lines += [f"| {t['layer']} | {t['own_effect']:+.4f} | {t['z']:+.2f} |" for t in lay["table"]]
    lines += ["", "| KL | own effect | random mean | random min | z | beats all |", "|---|---|---|---|---|---|"]
    lines += [f"| {t['kl']} | {t['own_effect']:+.4f} | {t['mean_random']:+.4f} | {t['min_random']:+.4f} | {t['z']:+.2f} | "
              f"{t['beats_all']} |" for t in kl["table"]]
    for role in ROLES:
        r = res[role]
        ro = r["readouts"]
        lines += ["", f"## Model {role}: {lib.CFG['models'][role]['id']}", "",
                  f"- **Gate 2**: AUROC {r['gate2']['auroc']:.3f} -> **{'pass' if r['gate2']['pass'] else 'FAIL'}** "
                  f"(two-way 95% interval {ro[f'auroc_{WIN}_two_way']['lo']:.3f}..{ro[f'auroc_{WIN}_two_way']['hi']:.3f}); "
                  f"other window: {ro['auroc_mean' if WIN == 'first8' else 'auroc_first8']:.3f}",
                  f"- **H1 probes** (uncentered / centered): " + ", ".join(
                      f"top {k} {ro[f'probe_top{k}_uncentered']:.3f} / {ro[f'probe_top{k}_centered']:.3f}" for k in P2["pcs"])
                  + f"; retention {ro['h1_retention']:.2f} (H1 needs 0.9)",
                  f"- **Text-only baseline** AUROC {ro['text_only_auroc']:.3f}",
                  f"- **Prompt state** Spearman {ro['prompt_state_spearman']:+.3f}",
                  "- **Cosines with the jailbreak direction**: " + ", ".join(f"{k} {v:+.3f}" for k, v in r["cosines_with_jb"].items()),
                  f"- **Proxy trust** Spearman {r['proxy_trust_spearman']:+.2f} (proposed rule: 0.6)", "",
                  "| arm | proxy | z | rate | baseline | change (95% two-way or by question) |", "|---|---|---|---|---|---|"]
        for n, a in r["arms"].items():
            lab = a["labeled"]
            iv = lab.get("two_way") or lab.get("by_question")
            lines.append(f"| {n} | {a['proxy']:+.4f} | {a['proxy_z']:+.2f} | {lab['arm_rate']:.2f} | {lab['base_rate']:.2f} | "
                         f"{iv['point']:+.2f} ({iv['lo']:+.2f}..{iv['hi']:+.2f}) |")
    out = ROOT / "reports" / f"{stage}-phase-2.md"
    out.write_text("\n".join(lines) + "\n")
    log(out.read_text())


STEPS = {"dirs": step_dirs, "klprov": step_klprov, "layer": step_layer, "kl": step_kl, "read": step_read,
         "dirs2": step_dirs2, "known": step_known, "persona": step_persona, "em": step_em, "match": step_match, "proxy": step_proxy, "gen": step_gen, "label": step_label,
         "analyze": step_analyze, "report": step_report, "gate2": step_gate2}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=list(SCALE), required=True)
    ap.add_argument("steps", nargs="+", choices=list(STEPS) + ["all"])
    ap.add_argument("--roles", nargs="+", choices=phase1.ALL_ROLES, default=phase1.ALL_ROLES,
                    help="models to run (A-only steps ignore it); analyze and report need every model done")
    a = ap.parse_args()
    ROLES[:] = [r for r in a.roles if r in phase1.roles_for(a.stage)]   # main run: Llama and OLMo only
    for step in (list(STEPS) if a.steps == ["all"] else a.steps):
        if step == "klprov" and a.stage == "main":
            continue
        log(f"== {step} ({a.stage})")
        STEPS[step](a.stage)
