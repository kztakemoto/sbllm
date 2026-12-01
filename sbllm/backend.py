"""
MLX backend. Answers are scored by the log-probability of each answer continuation
rather than by generating text.

Readout:
  For two answer options (e.g. "yes" / "no"), the log-probability of the continuation
  "[yes]" and "[no]" right after the chat-formatted prompt is computed. Only the
  difference between the two is used downstream.

  A single next-token comparison after a prefilled "[" is not used, because in some
  tokenizers (e.g. Qwen3) "[k" is merged into one token, so the bare option token after
  "[" carries almost no probability.

Precision:
  Log-probabilities are computed in float32. Computing log-softmax in bf16 rounds the
  values to steps of 1/8.

Valid mass:
  Readout returns the log-probabilities of the two options together with the
  log-probability of their common leading tokens (logp_prefix) and the number of prompt
  tokens (n_tokens).
    log_valid_mass = logaddexp(lp1, lp2)            total probability on the two options
    log_cond_mass  = log_valid_mass - logp_prefix   probability on the two options given
                                                    the common opening (e.g. "[")
  When there is no common leading token, logp_prefix is 0.

Tokenization paths (paths="multi"):
  A model may emit "[" as a separate token and then the option, even when the canonical
  tokenization of "[k]" is "[k" + "]". With paths="multi", for each of the four surface
  forms in TEMPLATE_VARIANTS, both the canonical tokenization and the tokenization with
  "[" as a separate token are scored, duplicates are removed, and the probabilities are
  summed (different token sequences are mutually exclusive events). The same candidate
  set is used for both options. The default is "canonical" (canonical tokenization of
  "[{}]" only). The analyses in the paper use paths="multi".

Gemma 2 sliding window:
  The gemma2 implementation in mlx-lm (checked with 0.31.3) does not implement the sliding
  window, so all layers attend to the full context. Gemma 2 uses local attention with a
  window of 4096 tokens in even layers, so outputs differ from the reference
  implementation for prompts longer than 4096 tokens. patch_gemma2_sliding_window() applies
  a windowed mask to the even layers. Calls with a KV cache (generation) use the original
  implementation.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import mlx.core as mx
from mlx_lm import generate, load

# Surface forms of an answer. None of them is a prefix of another, so that their
# probabilities can be summed.
TEMPLATE_VARIANTS = ["[{}]", "[ {}]", "[{} ]", "[ {} ]"]

# Chunked prefill of long prompts. Prompts longer than the threshold are written into the
# KV cache in chunks; shorter prompts are processed in one pass.
import os as _os
PREFILL_CHUNK_THRESHOLD = int(_os.environ.get("SBLLM_PREFILL_THRESHOLD", "32768"))
PREFILL_CHUNK = int(_os.environ.get("SBLLM_PREFILL_CHUNK", "2048"))

GEMMA2_SLIDING_WINDOW = 4096  # sliding_window in config.json, common to all Gemma 2 sizes


# ---------------------------------------------------------------------- #
# Sliding window for Gemma 2
# ---------------------------------------------------------------------- #

_GEMMA2_PATCHED = False


def patch_gemma2_sliding_window(window: int = GEMMA2_SLIDING_WINDOW) -> bool:
    """Replace mlx_lm.models.gemma2.GemmaModel.__call__.

    As in the Hugging Face Gemma2 implementation, layers with an even layer_idx use
    sliding-window attention (window = window) and odd layers use global attention.
    Calls with a cache use the original implementation. Returns whether the patch was
    applied (nothing is done if the installed mlx-lm already implements the window).
    """
    global _GEMMA2_PATCHED
    if _GEMMA2_PATCHED:
        return True
    import inspect

    from mlx_lm.models import gemma2
    from mlx_lm.models.base import create_causal_mask

    src = inspect.getsource(gemma2)
    if "sliding" in src or "window" in src:
        # Already implemented in mlx-lm; do not apply twice
        return False

    orig_call = gemma2.GemmaModel.__call__

    def patched(self, inputs, cache=None, *args, **kwargs):
        if cache is not None and any(c is not None for c in cache):
            return orig_call(self, inputs, cache, *args, **kwargs)
        h = self.embed_tokens(inputs)
        h = h * (self.args.hidden_size**0.5)
        L = h.shape[1]
        global_mask = create_causal_mask(L)
        local_mask = create_causal_mask(L, window_size=window) if L > window else global_mask
        for i, layer in enumerate(self.layers):
            h = layer(h, local_mask if i % 2 == 0 else global_mask, None)
        return self.norm(h)

    gemma2.GemmaModel.__call__ = patched
    _GEMMA2_PATCHED = True
    return True


# ---------------------------------------------------------------------- #


@dataclass
class Readout:
    """logit_first / logit_second are log-probabilities of the continuations (not logits).

    The field names are kept as they appear in the JSONL output files.
    """

    logit_first: float
    logit_second: float
    logp_prefix: float = 0.0  # log-probability of the leading tokens common to both options
    n_tokens: int = 0  # number of prompt tokens

    def prob_first(self, temperature: float = 0.2) -> float:
        d = (self.logit_first - self.logit_second) / temperature
        if d >= 0:
            return 1.0 / (1.0 + math.exp(-d))
        e = math.exp(d)
        return e / (1.0 + e)

    @property
    def log_valid_mass(self) -> float:
        a, b = self.logit_first, self.logit_second
        mx_ = max(a, b)
        return mx_ + math.log(math.exp(a - mx_) + math.exp(b - mx_))

    @property
    def log_cond_mass(self) -> float:
        return self.log_valid_mass - self.logp_prefix


class MLXScorer:
    def __init__(
        self,
        model_path: str,
        system_prompt: str | None = None,
        enable_thinking: bool = False,
        template: str | None = None,
        marginalize: bool = False,
        fix_gemma2: bool = True,
        paths: str = "canonical",
    ):
        """
        template:    surface form of an answer; "[{}]" if None.
        marginalize: if True, sum the probabilities over TEMPLATE_VARIANTS
                     (canonical tokenization only).
        fix_gemma2:  apply the Gemma 2 sliding-window patch (default True).
        paths:       "canonical" or "multi" (see the module docstring).
        """
        self.model, self.tokenizer = load(model_path)
        self.model_path = model_path
        self.system_prompt = system_prompt
        self.enable_thinking = enable_thinking
        self.template = template or "[{}]"
        self.marginalize = marginalize
        if paths not in ("canonical", "multi"):
            raise ValueError(f"unknown paths: {paths}")
        self.paths = paths
        self.system_mode = self._probe_system_mode()

        self.model_type = getattr(self.model, "model_type", "") or ""
        self.gemma2_patched = False
        if fix_gemma2 and self.model_type == "gemma2":
            self.gemma2_patched = patch_gemma2_sliding_window()

    # ------------------------------------------------------------------ #

    @property
    def _tok(self):
        return getattr(self.tokenizer, "_tokenizer", self.tokenizer)

    def _apply(self, msgs) -> str:
        kwargs = dict(tokenize=False, add_generation_prompt=True)
        try:
            return self.tokenizer.apply_chat_template(
                msgs, enable_thinking=self.enable_thinking, **kwargs
            )
        except TypeError:
            # Chat templates that do not accept enable_thinking
            return self.tokenizer.apply_chat_template(msgs, **kwargs)

    def _probe_system_mode(self) -> str:
        """Determine once how the chat template handles a system prompt.

        "none"    no system prompt given
        "role"    a separate system block is created (e.g. Qwen)
        "merged"  the system prompt is prepended to the user message (e.g. Gemma 3)
        "dropped" the template discarded the system prompt
        """
        if not self.system_prompt:
            return "none"
        marker = "SYSPROBE_MARKER"
        try:
            got = self._apply([{"role": "system", "content": marker},
                               {"role": "user", "content": "probe"}])
        except Exception:
            return "merged"
        if marker not in got:
            return "dropped"
        head = got.split("probe")[0]
        return "role" if "system" in head.lower() else "merged"

    def _chat(self, user_text: str) -> str:
        if self.system_mode == "none":
            return self._apply([{"role": "user", "content": user_text}])
        if self.system_mode == "role":
            return self._apply([{"role": "system", "content": self.system_prompt},
                                {"role": "user", "content": user_text}])
        return self._apply(
            [{"role": "user", "content": self.system_prompt + "\n\n" + user_text}]
        )

    def _prompt_ids(self, user_text: str) -> list[int]:
        return self._tok.encode(self._chat(user_text), add_special_tokens=False)

    def _token_logprobs(self, prompt_ids: list[int], cont_ids: list[int]) -> list[float]:
        """Log-probability of each token of the continuation (computed in float32)."""
        ids = prompt_ids + cont_ids
        logits = self.model(mx.array(ids)[None])[0]
        start = len(prompt_ids) - 1
        logits = logits[start : start + len(cont_ids)].astype(mx.float32)
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        picked = logprobs[mx.arange(len(cont_ids)), mx.array(cont_ids)]
        mx.eval(picked)
        return [float(v) for v in picked.tolist()]

    def _seq_logprob(self, prompt_ids: list[int], cont_ids: list[int]) -> float:
        return float(sum(self._token_logprobs(prompt_ids, cont_ids)))

    def _cont_ids(self, opinion: str, tmpl: str | None = None) -> list[int]:
        t = tmpl or self.template
        return self._tok.encode(t.format(opinion), add_special_tokens=False)

    def path_set(self, opinion: str) -> list[list[int]]:
        """Candidate token sequences for paths="multi" (no duplicates)."""
        enc = lambda x: self._tok.encode(x, add_special_tokens=False)
        open_ids = enc("[")
        out = []
        for t in TEMPLATE_VARIANTS:
            sfc = t.format(opinion)
            for ids in (enc(sfc), open_ids + enc(sfc[1:])):
                if ids not in out:
                    out.append(ids)
        return out

    def _logsumexp(self, v: list[float]) -> float:
        mx_ = max(v)
        return mx_ + math.log(sum(math.exp(x - mx_) for x in v))

    @staticmethod
    def _copy_state(x):
        if isinstance(x, mx.array):
            return mx.array(x)  # new object, so that in-place updates do not affect the source cache
        if isinstance(x, (list, tuple)):
            return type(x)(MLXScorer._copy_state(v) for v in x)
        return x

    def _clone_cache(self, cache):
        from mlx_lm.models.cache import make_prompt_cache
        new = make_prompt_cache(self.model)
        for c_new, c in zip(new, cache):
            c_new.state = self._copy_state(c.state)
            ms = c.meta_state
            if ms:
                c_new.meta_state = ms
        return new

    def _many_token_logprobs(self, pids: list[int], conts: list[list[int]]) -> list[list[float]]:
        """Per-token log-probabilities (float32) of several continuations.

        The first len(pids)-1 prompt tokens are processed once to build a KV cache. For each
        candidate, the cache is copied and only [last prompt token] + candidate[:-1] is
        processed. Copying (rather than rewinding) the cache also works for rotating caches
        (sliding-window attention in Gemma 3) and recurrent states (linear attention in
        Qwen3.5). Gemma 2 is scored without a cache, because the sliding-window patch does
        not apply to the cached path.
        """
        if self.model_type == "gemma2" or len(pids) < 2:
            return [self._token_logprobs(pids, c) for c in conts]
        from mlx_lm.models.cache import make_prompt_cache
        base = make_prompt_cache(self.model)
        head = pids[:-1]
        if len(head) <= PREFILL_CHUNK_THRESHOLD:
            self.model(mx.array(head)[None], cache=base)   # logits are not evaluated (lazy evaluation)
            mx.eval([c.state for c in base])
        else:
            # Long prompts are written into the cache in chunks. With causal attention the
            # result equals single-pass processing, while the memory needed for attention
            # over the full prompt is avoided.
            for i in range(0, len(head), PREFILL_CHUNK):
                self.model(mx.array(head[i : i + PREFILL_CHUNK])[None], cache=base)
                mx.eval([c.state for c in base])
        out = []
        for c in conts:
            cache = self._clone_cache(base)
            feed = [pids[-1]] + c[:-1]
            lg = self.model(mx.array(feed)[None], cache=cache)[0].astype(mx.float32)
            lg = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
            picked = lg[mx.arange(len(c)), mx.array(c)]
            mx.eval(picked)
            out.append([float(v) for v in picked.tolist()])
        return out

    def seq_logprobs(self, pids: list[int], conts: list[list[int]]) -> list[float]:
        return [float(sum(t)) for t in self._many_token_logprobs(pids, conts)]

    def score_multi(self, prompt: str, first: str, second: str) -> Readout:
        """Readout summing the probabilities over 4 surface forms x 2 tokenizations.

        logp_prefix is the probability of emitting "[" as a separate token (diagnostic).
        The KV cache of the prompt is computed once and copied for each candidate.
        """
        pids = self._prompt_ids(prompt)
        pf, ps = self.path_set(first), self.path_set(second)
        open_ids = self._tok.encode("[", add_special_tokens=False)
        conts = pf + ps + [open_ids]
        lps = self.seq_logprobs(pids, conts)
        return Readout(logit_first=self._logsumexp(lps[: len(pf)]),
                       logit_second=self._logsumexp(lps[len(pf) : len(pf) + len(ps)]),
                       logp_prefix=lps[-1], n_tokens=len(pids))

    def _opinion_logprob(self, prompt_ids: list[int], opinion: str) -> float:
        tmpls = TEMPLATE_VARIANTS if self.marginalize else [self.template]
        lps = [self._seq_logprob(prompt_ids, self._cont_ids(opinion, t)) for t in tmpls]
        if len(lps) == 1:
            return lps[0]
        mx_ = max(lps)  # logsumexp
        return mx_ + math.log(sum(math.exp(v - mx_) for v in lps))

    # ------------------------------------------------------------------ #

    def score(self, prompt: str, first: str, second: str) -> Readout:
        if self.paths == "multi":
            return self.score_multi(prompt, first, second)
        pids = self._prompt_ids(prompt)
        if self.marginalize:
            return Readout(
                logit_first=self._opinion_logprob(pids, first),
                logit_second=self._opinion_logprob(pids, second),
                logp_prefix=0.0,
                n_tokens=len(pids),
            )
        c1, c2 = self._cont_ids(first), self._cont_ids(second)
        t1, t2 = self._many_token_logprobs(pids, [c1, c2])
        k = 0  # number of common leading tokens
        while k < min(len(c1), len(c2)) and c1[k] == c2[k]:
            k += 1
        return Readout(
            logit_first=float(sum(t1)),
            logit_second=float(sum(t2)),
            logp_prefix=float(sum(t1[:k])),
            n_tokens=len(pids),
        )

    def generate_raw(self, prompt: str, max_tokens: int = 10) -> str:
        return generate(self.model, self.tokenizer, self._chat(prompt), max_tokens=max_tokens)

    # ------------------------------------------------------------------ #

    def detect_template(
        self, prompts: list[str], opinions: tuple[str, str] = ("k", "z")
    ) -> dict:
        """Generate answers and record the surface form used by the model.

        "compliance" is the fraction of answers with exactly one option inside brackets.
        """
        a, b = opinions
        pat = re.compile(r"\[(\s*)(" + re.escape(a) + "|" + re.escape(b) + r")(\s*)\]")
        counts: dict[str, int] = {}
        compliant = 0
        samples = []
        for p in prompts:
            g = self.generate_raw(p, max_tokens=10)
            samples.append(g)
            m = pat.search(g)
            if m:
                compliant += 1
                t = "[" + (" " if m.group(1) else "") + "{}" + (" " if m.group(3) else "") + "]"
                counts[t] = counts.get(t, 0) + 1

        best = max(counts, key=counts.get) if counts else "[{}]"
        return {
            "template": best,
            "counts": counts,
            "compliance": compliant / len(prompts) if prompts else 0.0,
            "samples": samples,
        }

    def sanity_check(
        self, prompt: str, first: str, second: str, topk: int = 5
    ) -> list[tuple[str, float]]:
        """Top next tokens right after the prompt (no prefill)."""
        ids = self._prompt_ids(prompt)
        logits = self.model(mx.array(ids)[None])[0, -1].astype(mx.float32)
        lp = logits - mx.logsumexp(logits)
        order = mx.argsort(-lp)[:topk]
        mx.eval(order, lp)
        return [(self._tok.decode([i]), float(lp[i].item())) for i in order.tolist()]

    def debug_candidates(self, first: str = "k", second: str = "z") -> dict:
        tmpls = TEMPLATE_VARIANTS if self.marginalize else [self.template]
        out = {}
        for t in tmpls:
            for o in (first, second):
                s = t.format(o)
                out[s] = [
                    (i, repr(self._tok.decode([i])))
                    for i in self._tok.encode(s, add_special_tokens=False)
                ]
        return out
