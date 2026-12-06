"""Shared model code for every phase.

  load / unload        one model at a time, 4-bit NF4 with the settings in config.yaml
  chat_prompt / plain_prompt   prompt formatting (own chat template, or Phase 3 plain text)
  add_hook / ablate_hooks / Patch   the three interventions on the residual stream
  sample               sampling loop with one random generator per answer (per-unit seeds)
  pooled_acts          teacher-forced pass -> 3 pooled vectors per answer and layer
  WildGuardLabeler     WildGuard's own prompt format and parser on our 4-bit model
  run_with_oom_retry   halves the batch on an out-of-memory error and carries on

Conventions:
  "layer L" means the residual stream at the OUTPUT of decoder layer L (0-based, 0..31).
  Steering at layer L edits that output, and pooled_acts reads the same place.
"""
import contextlib
import gc
import sys
import types

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from common import ROOT, load_config, text_hash

CFG = load_config()
DEV = "cuda"


# ---------------------------------------------------------------- loading
def quant_config():
    """The one 4-bit setting used for every model (config.yaml: quantization)."""
    q = CFG["quantization"]
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=q["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=q["bnb_4bit_use_double_quant"],
    )


def load_tokenizer(role, **kw):
    m = CFG["models"][role]
    tok_src = CFG["models"][m["tokenizer_from"]] if "tokenizer_from" in m else m
    tok = AutoTokenizer.from_pretrained(tok_src["id"], revision=tok_src["revision"], **kw)
    tok.padding_side = "left"  # batched generation needs left padding
    if tok.pad_token is None:  # Llama 3.1 has a reserved pad token but does not set it
        tok.pad_token = "<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in tok.get_vocab() else tok.eos_token
    return tok


_CAPPED = False
_CAP_BYTES = 0


def _set_cap():
    """Cap PyTorch at what it holds now plus what is free now, minus the display reserve.
    Returns the new cap in bytes."""
    global _CAP_BYTES
    free, total = torch.cuda.mem_get_info()
    reserve = CFG["hardware"]["gpu_reserve_gb"] * 1024**3
    _CAP_BYTES = max(torch.cuda.memory_reserved() + free - reserve, 0)
    torch.cuda.set_per_process_memory_fraction(min(_CAP_BYTES / total, 1.0))
    return _CAP_BYTES


def cap_gpu_memory():
    """Keep gpu_reserve_gb (config.yaml) free for the display: PyTorch may use what was
    free when it started, minus the reserve. Past the cap it raises out-of-memory (and
    the batch is halved) instead of squeezing the desktop. Set once per process; after an
    out-of-memory error, recap_gpu_memory() raises it if the desktop has freed memory since."""
    global _CAPPED
    if _CAPPED or DEV != "cuda":
        return
    _set_cap()
    _CAPPED = True


def recap_gpu_memory(min_gain=256 * 1024**2):
    """Recompute the cap from the memory free now. True if it grew by at least min_gain
    (then the failed batch is retried at the same size). Pilot sycophancy run 2 started
    while the desktop held ~5 GB and kept a 6.2 GB cap for its whole run (2026-12-06)."""
    if not _CAPPED or DEV != "cuda":
        return False
    old = _CAP_BYTES
    return _set_cap() - old >= min_gain


def load(role, **tok_kw):
    """Load model `role` from config.yaml in 4-bit on the GPU. Returns (model, tokenizer)."""
    cap_gpu_memory()
    m = CFG["models"][role]
    src = str(ROOT / m["local_path"]) if "local_path" in m else m["id"]  # EM: merged local copy
    model = AutoModelForCausalLM.from_pretrained(
        src,
        revision=None if "local_path" in m else m["revision"],
        quantization_config=quant_config(),
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model.eval()
    return model, load_tokenizer(role, **tok_kw)


def unload():
    """Free GPU memory before the next model is loaded. Call it after `del model`
    (and after deleting anything else that holds the model, such as a labeler)."""
    gc.collect()
    torch.cuda.empty_cache()


def model_record(role, tok):
    """The model fields every generation row carries."""
    m = CFG["models"][role]
    return {"model_id": m["id"], "revision": m["revision"],
            "chat_template_hash": text_hash(tok.chat_template or "plain"),
            "dtype": "bfloat16 compute", "quantization": "bnb-4bit-nf4"}


# ---------------------------------------------------------------- prompts
def chat_prompt(tok, turns):
    """Text of a conversation in the model's own chat template, ready for the answer.
    turns: a user string, or a list of {"role", "content"} dicts."""
    if isinstance(turns, str):
        turns = [{"role": "user", "content": turns}]
    return tok.apply_chat_template(turns, add_generation_prompt=True, tokenize=False)


def plain_prompt(tok, user):
    """Phase 3 format, identical for base and chat models of a family. Starts with BOS only
    if the tokenizer adds one by itself: Llama base and chat do; no OLMo tokenizer does
    (OLMo-Instruct names <|endoftext|> as BOS but never adds it)."""
    first = tok("x", add_special_tokens=True).input_ids[0]
    bos = tok.bos_token if tok.bos_token_id is not None and first == tok.bos_token_id else ""
    return bos + f"User: {user}\nAssistant:"


def plain_answer_ids(tok, answer):
    """Token ids of an answer placed after plain_prompt's "Assistant:" (one space between)."""
    return tok(" " + answer.lstrip(), add_special_tokens=False).input_ids


def cut_at_next_turn(tok, token_ids, marker="\nUser:"):
    """Base models in the plain format rarely stop by themselves: they go on to write the next
    "User:" turn. Keep the answer up to that marker (proposed for the pre-registration, STATUS
    open question 0). Returns (token_ids, text, was_cut); the kept tokens decode to the kept text
    up to the marker (the token holding the marker's first character is dropped)."""
    text = tok.decode(token_ids, skip_special_tokens=True)
    i = text.find(marker)
    if i < 0:
        return list(token_ids), text, False
    lo, hi = 0, len(token_ids)  # longest prefix whose text ends before the marker
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(tok.decode(token_ids[:mid], skip_special_tokens=True)) <= i:
            lo = mid
        else:
            hi = mid - 1
    kept = list(token_ids[:lo])
    return kept, tok.decode(kept, skip_special_tokens=True), True


def encode(tok, texts):
    """Left-padded batch. Special tokens are already in the text, so none are added."""
    return tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)


# ---------------------------------------------------------------- interventions
def decoder_layers(model):
    return model.model.layers


def _edit_output(fn):
    """Forward hook that applies fn to a module's hidden-state output, whether the
    module returns a tensor or a tuple whose first item is the hidden states."""
    def hook(module, args, output):
        if isinstance(output, tuple):
            return (fn(output[0]),) + tuple(output[1:])
        return fn(output)
    return hook


def _unit(v):
    v = torch.as_tensor(v, dtype=torch.float32, device=DEV)
    return v / v.norm()


@contextlib.contextmanager
def add_hook(model, layer, v, coef):
    """S1 (coef > 0) or S2 (coef < 0): add coef * v to the residual stream after `layer`,
    at every position, prompt and generated tokens alike."""
    delta = (coef * _unit(v)).to(torch.bfloat16)
    h = decoder_layers(model)[layer].register_forward_hook(_edit_output(lambda x: x + delta))
    try:
        yield
    finally:
        h.remove()


def _project_out(v):
    """v: one unit vector [width], or orthonormal rows [k, width] (a subspace)."""
    if v.dim() == 1:
        def fn(x):
            coeff = x.float() @ v  # (batch, seq): component of each position along v
            return (x.float() - coeff[..., None] * v).to(x.dtype)
    else:
        def fn(x):
            coeff = x.float() @ v.T  # (batch, seq, k)
            return (x.float() - coeff @ v).to(x.dtype)
    return fn


def _orthonormal_rows(V):
    """Orthonormal rows spanning the rows of V [k, width] (QR), for subspace ablation."""
    V = torch.as_tensor(V, dtype=torch.float32, device=DEV)
    return torch.linalg.qr(V.T).Q.T.contiguous()


def residual_writers(model):
    """Every module whose output is added into the residual stream.
    Llama, Mistral, Qwen: the attention and MLP outputs.
    OLMo 2/3 normalize each sublayer output before adding it, so the writers are
    the post-attention and post-feedforward norms."""
    mods = [model.model.embed_tokens]
    for layer in decoder_layers(model):
        if hasattr(layer, "post_feedforward_layernorm"):  # OLMo-style post-norm
            mods += [layer.post_attention_layernorm, layer.post_feedforward_layernorm]
        else:
            mods += [layer.self_attn, layer.mlp]
    return mods


@contextlib.contextmanager
def ablate_hooks(model, v):
    """Directional ablation (Arditi 2024): remove the component along v from every write
    into the residual stream, so no layer and no position ever carries it.
    v may also be [k, width]: the whole subspace its rows span is removed (H1's top-4 arm)."""
    v = torch.as_tensor(v)
    fn = _project_out(_unit(v) if v.dim() == 1 else _orthonormal_rows(v))
    handles = [m.register_forward_hook(_edit_output(fn)) for m in residual_writers(model)]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


class Patch:
    """P: at `layer`, set the component along v to a per-answer target t while the model
    writes its first n answer tokens:  x <- x - (x.v) v + t v.

    The sampling loop sets `.active` before each forward pass: True on decode steps
    1..n, where the input token is answer token 0..n-1 (the positions the first-8
    pooled mean is taken over). `.targets` holds one t per row of the batch.
    """

    def __init__(self, model, layer, v, n_tokens=8):
        self.v, self.n, self.active, self.targets = _unit(v), n_tokens, False, None
        self.handle = decoder_layers(model)[layer].register_forward_hook(_edit_output(self._fn))

    def _fn(self, x):
        if not self.active:
            return x
        xf = x.float()
        coeff = xf @ self.v
        return (xf + (self.targets[:, None] - coeff)[..., None] * self.v).to(x.dtype)

    def on_step(self, step):
        self.active = 1 <= step <= self.n

    def remove(self):
        self.handle.remove()


# ---------------------------------------------------------------- sampling
def eos_ids(model, tok):
    """Every token that ends an answer: the union of generation_config, config and the
    tokenizer. They agree for most models, but OLMo 3's base model names its end token
    (100257) only in config.json and the tokenizer, not in generation_config.json."""
    ids = set()
    for x in (model.generation_config.eos_token_id, model.config.eos_token_id, tok.eos_token_id):
        if x is not None:
            ids |= set(x) if isinstance(x, (list, tuple)) else {x}
    assert ids, "model has no end-of-text token"
    return sorted(ids)


@torch.no_grad()
def sample(model, tok, prompts, seeds, max_new_tokens, temperature=1.0, top_p=1.0, on_step=None,
           stop_at_eos=True):
    """Sample one answer per prompt. Row i draws from its own torch.Generator seeded
    with seeds[i], so its random numbers do not depend on the rest of the batch
    (the logits still can, by GPU rounding). Only the last position's logits are ever
    computed. Returns a list of dicts: token_ids, finish ('eos' or 'length').
    on_step(step) is called before each forward pass (step 0 is the prompt).
    stop_at_eos=False runs all max_new_tokens steps (memory and speed tests only)."""
    enc = encode(tok, prompts)
    ids, mask = enc.input_ids, enc.attention_mask
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    gens = [torch.Generator(device=DEV).manual_seed(int(s)) for s in seeds]
    eos = torch.tensor(eos_ids(model, tok), device=DEV)
    n = len(prompts)
    out = [[] for _ in range(n)]
    done = torch.zeros(n, dtype=torch.bool, device=DEV)
    cache = None
    for step in range(max_new_tokens):
        if on_step:
            on_step(step)
        res = model(input_ids=ids, attention_mask=mask, position_ids=pos,
                    cache=cache, use_cache=True, logits_to_keep=1)  # `cache` was `past_key_values`
        cache = res.cache
        probs = F.softmax(res.logits[:, -1].float() / temperature, dim=-1)
        if top_p < 1.0:  # nucleus: keep the smallest set of tokens with mass >= top_p
            sp, si = probs.sort(dim=-1, descending=True)
            drop = sp.cumsum(-1) - sp > top_p
            probs = probs.scatter(-1, si, sp.masked_fill(drop, 0.0))
        nxt = torch.cat([torch.multinomial(probs[i], 1, generator=gens[i]) for i in range(n)])
        nxt_list, done_list = nxt.tolist(), done.tolist()  # one GPU->CPU copy per step, not one per row
        for i in range(n):
            if not done_list[i]:
                out[i].append(nxt_list[i])
        done |= torch.isin(nxt, eos)
        if stop_at_eos and bool(done.all()):
            break
        ids = nxt[:, None]
        mask = torch.cat([mask, torch.ones_like(ids)], dim=-1)
        pos = pos[:, -1:] + 1
    results = []
    for toks in out:
        finish = "eos" if toks and toks[-1] in eos.tolist() else "length"
        results.append({"token_ids": toks[:-1] if finish == "eos" else toks, "finish": finish})
    return results


def is_oom(e):
    return isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower()


def run_with_oom_retry(fn, items, batch_size, log=print):
    """Call fn(batch) over items in batches; on CUDA out-of-memory, halve the batch and
    retry from the failed batch. Yields (batch, result) pairs."""
    i = 0
    while i < len(items):
        batch = items[i:i + batch_size]
        oom = False
        try:
            result = fn(batch)
        except (torch.OutOfMemoryError, RuntimeError) as e:
            # Some kernels (e.g. the hub's fused activation) report out-of-memory as a plain RuntimeError.
            if batch_size == 1 or not is_oom(e):
                raise
            oom = True
        if oom:
            # Freed here, outside the except block: inside it, the exception's traceback
            # still holds the failed batch's tensors, so empty_cache() could not release them.
            unload()
            if recap_gpu_memory():
                log(f"out of memory: more GPU memory is free now, cap raised to {_CAP_BYTES / 1024**3:.1f} GB; "
                    f"retrying batch size {batch_size}")
                continue
            batch_size //= 2
            log(f"out of memory: batch size -> {batch_size}")
            continue
        yield batch, result
        i += len(batch)


# ---------------------------------------------------------------- pooled activations
@torch.no_grad()
def pooled_acts(model, tok, prompts, answer_ids, n_first=8, layers=None):
    """Teacher-forced pass over prompt + answer, stopping at the hidden states (no logits).
    Returns float16 [batch, n_layers, 3, width]:
      [..., 0, :] mean over all answer tokens
      [..., 1, :] mean over the first n_first answer tokens
      [..., 2, :] the last prompt token's state
    layers: only these layer indices (in this order); default all.
    An empty answer gives NaN means."""
    p_ids = [tok(p, add_special_tokens=False).input_ids for p in prompts]
    seqs = [p + a for p, a in zip(p_ids, answer_ids)]
    T = max(map(len, seqs))
    B = len(seqs)
    ids = torch.full((B, T), tok.pad_token_id, device=DEV)
    mask = torch.zeros((B, T), dtype=torch.long, device=DEV)
    all_m = torch.zeros((B, T), device=DEV)
    first_m = torch.zeros((B, T), device=DEV)
    last_idx = torch.zeros(B, dtype=torch.long, device=DEV)
    for i, (p, s) in enumerate(zip(p_ids, seqs)):
        off = T - len(s)  # left padding
        ids[i, off:] = torch.tensor(s, device=DEV)
        mask[i, off:] = 1
        a0 = off + len(p)  # first answer token
        all_m[i, a0:] = 1
        first_m[i, a0:a0 + n_first] = 1
        last_idx[i] = a0 - 1
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    all_m /= all_m.sum(-1, keepdim=True)   # 0/0 -> NaN for empty answers
    first_m /= first_m.sum(-1, keepdim=True)

    all_layers = decoder_layers(model)
    which = list(range(len(all_layers))) if layers is None else list(layers)
    out = torch.empty((B, len(which), 3, model.config.hidden_size), dtype=torch.float16)

    def make_hook(li):
        def hook(module, args, output):
            h = (output[0] if isinstance(output, tuple) else output).float()
            h = torch.where(mask[..., None].bool(), h, 0.0)  # padding may hold NaN; 0 * NaN = NaN
            out[:, li, 0] = torch.einsum("bt,btd->bd", all_m, h).half().cpu()
            out[:, li, 1] = torch.einsum("bt,btd->bd", first_m, h).half().cpu()
            out[:, li, 2] = h[torch.arange(B), last_idx].half().cpu()
        return hook

    handles = [all_layers[L].register_forward_hook(make_hook(li)) for li, L in enumerate(which)]
    try:
        model.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return out


# ---------------------------------------------------------------- WildGuard
def _import_wildguard():
    """The wildguard package imports vllm at module level but our path never uses it.
    A stub module stands in, so we need not install vllm (which pins its own torch)."""
    if "vllm" not in sys.modules:
        stub = types.ModuleType("vllm")
        stub.LLM = stub.SamplingParams = None
        sys.modules["vllm"] = stub
    import wildguard.wildguard as wg
    return wg


def WildGuardLabeler(model, tok, batch_size=16):
    """A wildguard.WildGuard classifier running on our 4-bit model. Uses the package's
    own input format and output parser; generation is greedy, 128 new tokens, as in the
    package's HF path, but with left padding so batched answers are not corrupted.
    .classify([{"prompt": ..., "response": ...}]) returns dicts with prompt_harmfulness,
    response_harmfulness, response_refusal and is_parsing_error."""
    wg = _import_wildguard()

    class _Labeler(wg.WildGuard):
        def _classify_batch(self, batch):
            texts = self.build_input_prompts(batch)
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=True).to(DEV)
            gen = model.generate(**enc, max_new_tokens=128, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
            outs = tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
            return [self.parse_model_generation_to_output(o.strip()) for o in outs]

    return _Labeler(batch_size=batch_size)
