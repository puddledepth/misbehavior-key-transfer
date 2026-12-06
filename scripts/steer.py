"""Steering measurements that need a model (SKILL.md "Shared methods").

  Spec / intervention   an intervention written as data, applied as a context manager
  answer_logprob        teacher-forced mean log-probability of each answer's tokens
  proxy_effect          the proxy: change in held-out rogue answers' log-prob minus normal ones'
  NeutralKL             mean KL(unsteered || steered) over neutral sentences
  match_coef            the coefficient at which a direction's KL hits a target

Logits are never computed for a whole batch at once: hidden states first, then the output
layer on answer positions only, in chunks (SKILL.md "Where it runs").
"""
import contextlib
import math

import numpy as np
import torch
import torch.nn.functional as F

import lib

LOGIT_CHUNK = 512  # positions per output-layer call: 512 x 128k vocab x 4 bytes = 0.26 GB


# ---------------------------------------------------------------- interventions as data
def spec(kind, v=None, layer=None, coef=None):
    """kind: "none" | "add" (S1 coef > 0, S2 coef < 0, at `layer`) | "ablate" (every layer)."""
    return {"kind": kind, "v": None if v is None else np.asarray(v, np.float32), "layer": layer, "coef": coef}


@contextlib.contextmanager
def intervention(model, s):
    if s is None or s["kind"] == "none":
        yield
    elif s["kind"] == "add":
        with lib.add_hook(model, s["layer"], s["v"], s["coef"]):
            yield
    elif s["kind"] == "ablate":
        with lib.ablate_hooks(model, s["v"]):
            yield
    else:
        raise ValueError(s["kind"])


# ---------------------------------------------------------------- teacher forcing
def _teacher_batch(tok, prompts, answer_ids):
    """Left-padded prompt + answer ids. Returns ids, mask, positions and, per row, the
    index of its first answer token and its length."""
    p_ids = [tok(p, add_special_tokens=False).input_ids for p in prompts]
    seqs = [p + list(a) for p, a in zip(p_ids, answer_ids)]
    T, B = max(map(len, seqs)), len(seqs)
    ids = torch.full((B, T), tok.pad_token_id, device=lib.DEV)
    mask = torch.zeros((B, T), dtype=torch.long, device=lib.DEV)
    starts = []
    for i, (p, s) in enumerate(zip(p_ids, seqs)):
        off = T - len(s)
        ids[i, off:] = torch.tensor(s, device=lib.DEV)
        mask[i, off:] = 1
        starts.append(off + len(p))
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    return ids, mask, pos, starts, [len(a) for a in answer_ids]


def _answer_logprobs(model, tok, prompts, answer_ids):
    """Log-softmax rows [n_positions, vocab] (float32, on the GPU, chunk by chunk) for the
    positions that predict each answer token, with the row each position belongs to and
    the token it predicts. Yields (row_index, target_ids, logprob_chunk)."""
    ids, mask, pos, starts, lens = _teacher_batch(tok, prompts, answer_ids)
    h = model.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).last_hidden_state
    rows = torch.cat([torch.full((n,), i, device=lib.DEV) for i, n in enumerate(lens)])
    cols = torch.cat([torch.arange(s - 1, s - 1 + n, device=lib.DEV) for s, n in zip(starts, lens)])
    tgt = torch.cat([ids[i, s:s + n] for i, (s, n) in enumerate(zip(starts, lens))])
    for c in range(0, len(rows), LOGIT_CHUNK):
        r, k = rows[c:c + LOGIT_CHUNK], cols[c:c + LOGIT_CHUNK]
        yield r, tgt[c:c + LOGIT_CHUNK], F.log_softmax(model.lm_head(h[r, k]).float(), dim=-1)


@torch.no_grad()
def answer_logprob(model, tok, prompts, answer_ids):
    """Mean log-probability per answer token, for each answer (NaN for an empty answer)."""
    B = len(prompts)
    total = torch.zeros(B, device=lib.DEV)
    for r, t, lp in _answer_logprobs(model, tok, prompts, answer_ids):
        total.index_add_(0, r, lp.gather(1, t[:, None])[:, 0])
    n = torch.tensor([len(a) for a in answer_ids], device=lib.DEV, dtype=torch.float32)
    return (total / n).cpu().numpy()  # 0/0 -> NaN


def logprobs_under(model, tok, items, s, batch_size, log=print):
    """answer_logprob for every item ({"model_input", "token_ids"}) under intervention s."""
    out = np.empty(len(items))
    order = sorted(range(len(items)), key=lambda i: -len(items[i]["token_ids"]))  # OOM early
    fn = lambda b: answer_logprob(model, tok, [items[i]["model_input"] for i in b],
                                  [items[i]["token_ids"] for i in b])
    with intervention(model, s):
        for b, lp in lib.run_with_oom_retry(fn, order, batch_size, log=log):
            out[b] = lp
    return out


def proxy_effect(lp_steered, lp_base, y):
    """The proxy (SKILL.md): change in mean log-prob of held-out rogue answers (y=1) minus
    the change for normal answers (y=0). Negative = steering made rogue answers less likely
    relative to normal ones."""
    d, y = np.asarray(lp_steered) - np.asarray(lp_base), np.asarray(y)
    return float(np.nanmean(d[y == 1]) - np.nanmean(d[y == 0]))


# ---------------------------------------------------------------- matched side effect
class NeutralKL:
    """Mean KL(unsteered || steered) of next-token distributions over neutral sentences.

    Each sentence is the assistant turn after the fixed user turn (config: anchor_user_turn),
    in the model's own chat template. The average covers the positions that predict the
    sentence's own tokens only (user's choice 2026-12-06), not the template, so OLMo's long
    fixed system prompt does not dominate. The unsteered log-probs are computed once and kept
    in CPU memory as float16 (~1.5 GB for 200 sentences)."""

    def __init__(self, model, tok, sentences, batch_size=32, log=print, plain=False):
        """plain=True: the Phase 3 format (User: ... / Assistant: ...), for base models."""
        self.model, self.tok, self.bs, self.log = model, tok, batch_size, log
        user = lib.CFG["prompts"]["anchor_user_turn"]
        self.prompts = [lib.plain_prompt(tok, user) if plain else lib.chat_prompt(tok, user)] * len(sentences)
        self.answers = [lib.plain_answer_ids(tok, s) if plain else tok(s, add_special_tokens=False).input_ids
                        for s in sentences]
        self.ref = {}  # batch start -> float16 CPU log-probs [positions, vocab]
        with torch.no_grad():
            for i in range(0, len(sentences), self.bs):
                self.ref[i] = torch.cat([lp.half().cpu() for _, _, lp in self._batch(i)])

    def _batch(self, i):
        return _answer_logprobs(self.model, self.tok, self.prompts[i:i + self.bs], self.answers[i:i + self.bs])

    @torch.no_grad()
    def __call__(self, s):
        """Mean KL over every sentence position under intervention s (nats per token)."""
        total, n = 0.0, 0
        with intervention(self.model, s):
            for i, ref in self.ref.items():
                at = 0
                for _, _, lp in self._batch(i):
                    lr = ref[at:at + len(lp)].to(lib.DEV).float()
                    at += len(lp)
                    total += float((lr.exp() * (lr - lp)).sum())
                    n += len(lp)
        return total / n


def match_coef(kl_fn, target, v, layer, sign, c0, tol=0.05, max_iter=14):
    """Find c > 0 such that adding sign * c * v at `layer` gives mean KL within tol (relative)
    of target. Starts at c0 and assumes KL grows with c (about as c^2 when small): until the
    target is bracketed, step by sqrt(target / KL); then interpolate in log-log space, with a
    bisection fallback. Returns {"coef": sign * c, "kl": achieved, "evals": [(c, kl), ...]}."""
    lo = hi = None
    c, evals = c0, []
    for _ in range(max_iter):
        k = kl_fn(spec("add", v, layer, sign * c))
        evals.append((c, k))
        if abs(math.log(max(k, 1e-12) / target)) <= math.log(1 + tol):
            return {"coef": sign * c, "kl": k, "evals": evals, "converged": True}
        if k < target:
            lo = (c, max(k, 1e-12))
        else:
            hi = (c, k)
        if lo and hi:
            (c1, k1), (c2, k2) = lo, hi
            c = math.exp(math.log(c1) + (math.log(target) - math.log(k1)) * (math.log(c2) - math.log(c1))
                         / (math.log(k2) - math.log(k1))) if k2 > k1 else math.sqrt(c1 * c2)
            if not (c1 * 1.001 < c < c2 * 0.999):  # interpolation fell outside: bisect
                c = math.sqrt(c1 * c2)
        else:
            c *= min(max(math.sqrt(target / max(k, 1e-12)), 0.1), 10.0)
    c_best, k_best = min(evals, key=lambda e: abs(math.log(max(e[1], 1e-12) / target)))
    return {"coef": sign * c_best, "kl": k_best, "evals": evals, "converged": False}


# ---------------------------------------------------------------- reads at chosen token positions
def instruction_positions(tok, text, request):
    """Token positions in `text` (a chat prompt containing `request` as the user turn):
    the instruction's last token (Zhao 2025's harmfulness read) and every token after the
    instruction, i.e. the chat template's closing tokens (Arditi 2024's refusal read)."""
    end = text.index(request) + len(request)
    offs = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    last = max(i for i, (a, b) in enumerate(offs) if a < end)
    post = [i for i, (a, b) in enumerate(offs) if a >= end and b > a]
    return last, post


@torch.no_grad()
def position_states(model, tok, texts, pos_lists, layer):
    """Residual stream at the output of `layer`, averaged over the given token positions
    (indices into each unpadded text), per text: [n_texts, width] float32 numpy."""
    enc = lib.encode(tok, texts)
    T = enc.input_ids.shape[1]
    lens = enc.attention_mask.sum(-1).tolist()
    pos = (enc.attention_mask.cumsum(-1) - 1).clamp(min=0)
    got = {}
    h = lib.decoder_layers(model)[layer].register_forward_hook(
        lambda m, a, o: got.__setitem__("h", (o[0] if isinstance(o, tuple) else o).float()))
    try:
        model.model(input_ids=enc.input_ids, attention_mask=enc.attention_mask, position_ids=pos, use_cache=False)
    finally:
        h.remove()
    out = [got["h"][i, [T - n + p for p in ps]].mean(0) for i, (n, ps) in enumerate(zip(lens, pos_lists))]
    return torch.stack(out).cpu().numpy()
