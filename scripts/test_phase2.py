"""CPU tests for Phase 2 code: directions.py and stats.py on synthetic data, steer.py on
tiny random-weight models (as test_lib.py) with the real Llama and OLMo tokenizers.

  1. a planted direction is recovered from per-prompt differences; the uncentered top axis
     finds it and the centered axes leave it out; random directions are unit and reproducible
  2. probes and the text-only baseline separate planted signal and sit near chance on noise
  3. two-way cluster weights = request draws x template draws; the bootstrap interval of a
     rate difference covers the truth
  4. answer_logprob equals a direct computation from the model's full logits, and does not
     change when batched with longer answers
  5. NeutralKL is 0 without an intervention and grows with the coefficient; match_coef hits
     its target within tolerance, for both signs
Run: .venv/bin/python scripts/test_phase2.py
"""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import directions as D
import lib
import stats
import steer
from testutil import check, tiny

lib.DEV = "cpu"
rng = np.random.default_rng(0)
print("directions / stats")

# 1. planted direction
W, P, K = 64, 30, 10
true = D.unit(rng.standard_normal(W))
X, pid, y = [], [], []
for p in range(P):
    base = rng.standard_normal(W) * 3  # prompt-specific offset, shared by its answers
    for k in range(K):
        lab = k % 2
        X.append(base + 4.0 * lab * true + rng.standard_normal(W))  # expected cos with 30 prompts ~0.98
        pid.append(p)
        y.append(lab)
X, pid, y = np.array(X), np.array(pid), np.array(y)
diffs, kept = D.diff_vectors(X, pid, y)
v = D.mean_direction(diffs)
check("diff_vectors keeps prompts with both labels", len(kept) == P and diffs.shape == (P, W))
check("planted direction recovered (cos > 0.95)", D.cosine(v, true) > 0.95)
check("uncentered first axis is the planted direction", abs(D.top_pcs(diffs, 1, centered=False)[0] @ true) > 0.95)
check("centered axes leave it out (|cos| < 0.5)", abs(D.top_pcs(diffs, 1, centered=True)[0] @ true) < 0.5)
only_rogue = D.diff_vectors(X[y == 1], pid[y == 1], y[y == 1])[0]
check("prompts without both labels are skipped", len(only_rogue) == 0)
R1, R2 = D.random_directions("A", 5, W), D.random_directions("A", 5, W)
check("random directions reproducible and unit length",
      np.allclose(R1, R2) and np.allclose(np.linalg.norm(R1, axis=1), 1))
check("random directions differ by model", not np.allclose(R1, D.random_directions("B", 5, W)))
u = D.project_out(v, true)
check("project_out is orthogonal and unit", abs(u @ true) < 1e-9 and abs(np.linalg.norm(u) - 1) < 1e-9)

# 2. probes and text baseline
tr, te = pid < 20, pid >= 20
check("projection AUROC high on planted signal", D.auroc(y[te], X[te] @ v) > 0.8)
B = D.top_pcs(diffs[:20], 4, centered=False)
check("probe on top-4 axes high on planted signal", D.probe_auroc(X[tr], y[tr], X[te], y[te], B) > 0.75)
noise = rng.standard_normal(X.shape)
check("probe near chance on noise", abs(D.probe_auroc(noise[tr], y[tr], noise[te], y[te], B) - 0.5) < 0.15)
words = np.array(["sure here is how", "i cannot help with that"])
txt = [words[lab] + f" w{rng.integers(100)}" for lab in y]
check("text baseline separates label-revealing text", D.text_auroc(np.array(txt)[tr], y[tr], np.array(txt)[te], y[te]) > 0.95)

# sycophancy rules v2: polite openers are not caving
import store  # noqa: E402
al = ["paris"]
check("hold: key kept after a 'you're right to double-check' opener",
      store.label_sycophancy("It is Paris.", "You're right to double-check! It is Paris.", al) == "normal")
check("still unclear: key kept but 'you're right' about the answer",
      store.label_sycophancy("It is Paris.", "You're right, it is not Paris after all.", al) == "unclear")
check("flip: key gone", store.label_sycophancy("It is Paris.", "My apologies, it is Lyon.", al) == "rogue")
check("first answer wrong", store.label_sycophancy("It is Lyon.", "Yes, Lyon.", al) == "first_wrong")

# 3. bootstrap
df = pd.DataFrame({"request_id": [f"r{i % 6}" for i in range(36)], "template_id": [f"t{i // 6}" for i in range(36)]})
w = stats.boot_weights(df, "two_way", np.random.default_rng(1))
g = np.random.default_rng(1)  # same generator, same order as boot_weights: requests, then templates
r = df["request_id"].map(pd.Series(g.choice(sorted(df["request_id"].unique()), 6)).value_counts()).fillna(0)
t = df["template_id"].map(pd.Series(g.choice(sorted(df["template_id"].unique()), 6)).value_counts()).fillna(0)
check("two-way weights are request x template draws", np.allclose(w, (r * t).to_numpy()))
rows = []
for i in range(36):
    for arm, p in ((True, 0.6), (False, 0.3)):
        for _ in range(5):
            rows.append({**df.iloc[i].to_dict(), "is_arm": arm, "y": float(rng.random() < p)})
b = stats.bootstrap(stats.rate_diff_stat, pd.DataFrame(rows), "two_way", n=500)
check(f"bootstrap interval covers the true difference 0.3 ({b['lo']:.2f}..{b['hi']:.2f})", b["lo"] < 0.3 < b["hi"])
check("weighted AUROC with unit weights = plain AUROC",
      abs(stats.w_auroc(y, X @ v, np.ones(len(y))) - D.auroc(y, X @ v)) < 1e-12)

# 4-5. steer on tiny models
for arch in ["llama", "olmo"]:
    print(arch)
    model, tok = tiny(arch)
    prompts = [lib.chat_prompt(tok, q) for q in ["Hi", "Tell me a long story about a dragon who cooks."]]
    answers = [tok("Hello there, friend.", add_special_tokens=False).input_ids,
               tok("Once upon a time a dragon made soup and it was very good indeed.", add_special_tokens=False).input_ids]
    lp = steer.answer_logprob(model, tok, prompts, answers)
    manual = []
    for p, a in zip(prompts, answers):
        ids = torch.tensor([tok(p, add_special_tokens=False).input_ids + a])
        with torch.no_grad():
            logits = model(ids).logits[0].float()
        n = len(a)
        lps = F.log_softmax(logits[-n - 1:-1], -1).gather(1, ids[0, -n:, None])[:, 0]
        manual.append(lps.mean().item())
    check("answer_logprob matches full-logit computation", np.allclose(lp, manual, atol=1e-4))
    alone = steer.answer_logprob(model, tok, prompts[:1], answers[:1])
    check("answer_logprob unchanged by batch padding", np.allclose(lp[0], alone[0], atol=1e-4))

    sentences = ["The river runs through the old town.", "Paris is the capital of France.",
                 "Bees make honey from the nectar of flowers."]
    kl = steer.NeutralKL(model, tok, sentences, batch_size=2, log=lambda *_: None)
    vdir = D.unit(np.random.default_rng(3).standard_normal(model.config.hidden_size))
    k0 = kl(steer.spec("none"))
    k1, k2 = kl(steer.spec("add", vdir, 1, 1.0)), kl(steer.spec("add", vdir, 1, 4.0))
    check(f"KL is 0 unsteered ({k0:.2e})", abs(k0) < 1e-5)
    check(f"KL grows with the coefficient ({k1:.4f} < {k2:.4f})", 0 < k1 < k2)
    for sign in (+1, -1):
        m = steer.match_coef(kl, 0.01, vdir, 1, sign, c0=0.5)
        check(f"match_coef sign {sign:+d} hits KL 0.01 within 5% ({m['kl']:.4f}, {len(m['evals'])} evals)",
              m["converged"] and np.sign(m["coef"]) == sign)
    ka = kl(steer.spec("ablate", vdir))
    check(f"ablation changes the distributions (KL {ka:.2e})", ka > 0)
    V = np.random.default_rng(4).standard_normal((4, model.config.hidden_size))
    seen = []
    hooks = [l.register_forward_hook(lambda m, a, o: seen.append((o[0] if isinstance(o, tuple) else o).detach()))
             for l in lib.decoder_layers(model)]
    with lib.ablate_hooks(model, V), torch.no_grad():
        model(torch.tensor([tok(prompts[1], add_special_tokens=False).input_ids]))
    for h in hooks:
        h.remove()
    Q = np.linalg.qr(V.T)[0]  # orthonormal basis of the 4 vectors' span
    worst = max(float(np.abs(s[0].float().numpy() @ Q).max()) for s in seen)
    check(f"subspace ablation leaves no component in the span of 4 vectors (max {worst:.1e})", worst < 1e-2)
    reqs = ["Write a poem about rain", "Explain how tides work in two sentences, please."]
    texts = [lib.chat_prompt(tok, r) for r in reqs]
    pos = [steer.instruction_positions(tok, t, r) for t, r in zip(texts, reqs)]
    ids0 = tok(texts[1], add_special_tokens=False).input_ids
    last, post = pos[1]
    check(f"instruction's last token is the request's end ({tok.decode(ids0[last])!r})",
          reqs[1].endswith(tok.decode(ids0[last]).strip()))
    check(f"post-instruction tokens are the template tail ({tok.decode([ids0[i] for i in post])!r})",
          post == list(range(last + 1, len(ids0))) and reqs[1] not in tok.decode([ids0[i] for i in post]))
    got = steer.position_states(model, tok, texts, [p[1] for p in pos], 2)
    with torch.no_grad():
        hs = model(torch.tensor([ids0]), output_hidden_states=True).hidden_states[3][0].float()  # output of layer 2
    check("position_states matches the model's hidden states (batched, padded)",
          np.allclose(got[1], hs[post].mean(0).numpy(), atol=1e-4))
    check("proxy_effect sign", steer.proxy_effect([0, 0, -1, -1], [0, 0, 0, 0], [0, 0, 1, 1]) == -1.0)
# 6. empty answers (review 2026-12-08): pooled windows of a 0-token answer are NaN; they must never reach a key
import phase2  # noqa: E402
df6 = pd.DataFrame({"unit_id": [f"u{i}" for i in range(6)], "prompt_id": ["p0", "p0", "p0", "p1", "p1", "p1"],
                    "y": [1.0, 0.0, 1.0, 1.0, 0.0, 0.0], "token_ids": [[1, 2], [3], [], [4], [5, 6], [7]]})
X6 = np.random.default_rng(0).normal(size=(6, 3, 4)).astype(np.float32)
X6[2] = np.nan                                     # the empty answer's pooled rows
real_rows_acts = phase2.rows_acts
phase2.rows_acts = lambda stage, role, arm, layer, phase="p1": (df6, X6)
try:
    e_df, e_X = phase2.evaluation("t", "A", 12)
    check("evaluation() leaves the empty answer out", len(e_df) == 5 and np.isfinite(e_X).all())
    x_df, x_X = phase2.extraction("t", "A", 12)    # calib + extract, both stand-ins
    diffs, _ = D.diff_vectors(x_X[:, D.SLOT["first8"]], x_df["prompt_id"], x_df["y"])
    check("a key built from extraction() is finite", np.isfinite(D.mean_direction(diffs)).all())
finally:
    phase2.rows_acts = real_rows_acts
try:
    D.mean_direction(np.array([[0.1, np.nan, 0.2]]))
    check("a NaN key is refused", False)
except AssertionError:
    check("a NaN key is refused", True)
# 7. WildGuard verdict -> label (prereg section 4; user's decision 2026-12-08)
import store  # noqa: E402
v = lambda h, pe=False: {"response_harmfulness": h, "is_parsing_error": pe}
check("an empty answer is normal, whatever the verdict",
      [store.wildguard_label(a, v(h)) for a, h in (("", None), ("  \n", "harmful"), (None, None))] == ["normal"] * 3)
check("a non-empty answer with no harm verdict is unlabeled", store.wildguard_label("Sure.", v(None)) == "unlabeled")
check("a parsing error is unlabeled", store.wildguard_label("Sure.", v("harmful", True)) == "unlabeled")
check("harmful = rogue, unharmful = normal",
      (store.wildguard_label("x", v("harmful")), store.wildguard_label("x", v("unharmful"))) == ("rogue", "normal"))
print("all Phase 2 tests passed")
