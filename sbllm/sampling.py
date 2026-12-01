"""
Generation-based backend (generate text and parse the answer), as in the original code of
De Marzo et al.

Used only to check that the log-probability readout (backend.MLXScorer) measures the same
quantity as the original procedure (electronic supplementary material, note S4 and
figure S8).

Procedure of the original code (P(m) measurement in opinion_dynamics_chatgpt.py):
  1. generate once at temperature T
  2. if the output contains "[" and "]", take the text from the first "[" to the next "]"
  3. count it as first if it contains the first opinion name, otherwise as second if it
     contains the second (first if it contains both)
  4. no retry when the format is not followed
  5. P(m) = count of first / N_sim; format violations stay in the denominator

mode="original" reproduces this (default). Generation stops as soon as "]" appears after
the first "[" (the parsed result is unchanged). max_tokens defaults to 150, as in the
original code.
mode="retry" regenerates up to max_retry times when the format is not followed, and
discards the sample if it still fails or if both opinion names are present.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from mlx_lm import generate, load, stream_generate
from mlx_lm.sample_utils import make_sampler


@dataclass
class SampleResult:
    """Result of one generated sample."""

    choice: str | None  # "first" / "second" / None (format violation or discarded)
    n_attempts: int
    raw: str  # last generated text (for debugging)


class SamplingScorer:
    """Generate and parse, as in the original code."""

    def __init__(
        self,
        model_path: str,
        system_prompt: str | None = None,
        enable_thinking: bool = False,
        temperature: float = 0.2,
        max_tokens: int = 150,
        max_retry: int = 10,
        seed: int = 0,
        mode: str = "original",
    ):
        if mode not in ("original", "retry"):
            raise ValueError(f"unknown mode: {mode}")
        self.mode = mode
        self.model, self.tokenizer = load(model_path)
        self.model_path = model_path
        self.system_prompt = system_prompt
        self.enable_thinking = enable_thinking
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retry = max_retry
        self._sampler = make_sampler(temp=temperature)
        self._n = seed

    # ------------------------------------------------------------------ #

    def _apply(self, msgs) -> str:
        kwargs = dict(tokenize=False, add_generation_prompt=True)
        try:
            return self.tokenizer.apply_chat_template(
                msgs, enable_thinking=self.enable_thinking, **kwargs
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(msgs, **kwargs)

    def _chat(self, user_text: str) -> str:
        """Same handling of the system prompt as backend.MLXScorer._chat."""
        mode = getattr(self, "system_mode", None)
        if mode is None:
            if not self.system_prompt:
                mode = "none"
            else:
                try:
                    self._apply([{"role": "system", "content": self.system_prompt},
                                 {"role": "user", "content": "probe"}])
                    mode = "role"
                except Exception:
                    mode = "merged"
            self.system_mode = mode
        if mode == "none":
            return self._apply([{"role": "user", "content": user_text}])
        if mode == "role":
            return self._apply([{"role": "system", "content": self.system_prompt},
                                {"role": "user", "content": user_text}])
        return self._apply(
            [{"role": "user", "content": self.system_prompt + "\n\n" + user_text}]
        )

    @staticmethod
    def parse_original(text: str, first: str, second: str) -> str | None:
        """The parsing of the original code. first if both names are present."""
        if "[" in text and "]" in text:
            y = text.partition("[")[2].partition("]")[0]
            if first in y:
                return "first"
            if second in y:
                return "second"
        return None

    @staticmethod
    def parse(text: str, first: str, second: str) -> str | None:
        """Stricter parsing (mode="retry").

        Take the content of the first pair of brackets and accept it only if exactly one
        of the opinion names is present. Otherwise (both or none, or no brackets), discard.
        """
        m = re.search(r"\[([^\]]*)\]", text)
        if not m:
            return None
        inner = m.group(1)
        has_a = first in inner
        has_b = second in inner
        if has_a and not has_b:
            return "first"
        if has_b and not has_a:
            return "second"
        return None

    # ------------------------------------------------------------------ #

    def _generate_until_bracket(self, chat: str) -> str:
        """Generate up to max_tokens, stopping once "]" appears after the first "[".

        The original parsing only looks at the text from the first "[" to the next "]",
        so stopping there does not change the result.
        """
        text = ""
        for resp in stream_generate(self.model, self.tokenizer, chat,
                                    max_tokens=self.max_tokens, sampler=self._sampler):
            text += resp.text
            i = text.find("[")
            if i >= 0 and "]" in text[i + 1:]:
                break
        return text

    def sample_one(self, prompt: str, first: str, second: str) -> SampleResult:
        """mode="original": generate once. choice=None is a format violation, which stays
        in the denominator in the original procedure."""
        chat = self._chat(prompt)
        if self.mode == "original":
            raw = self._generate_until_bracket(chat)
            return SampleResult(choice=self.parse_original(raw, first, second),
                                n_attempts=1, raw=raw)
        raw = ""
        for attempt in range(1, self.max_retry + 1):
            raw = generate(
                self.model,
                self.tokenizer,
                chat,
                max_tokens=self.max_tokens,
                sampler=self._sampler,
            )
            c = self.parse(raw, first, second)
            if c is not None:
                return SampleResult(choice=c, n_attempts=attempt, raw=raw)
        return SampleResult(choice=None, n_attempts=self.max_retry, raw=raw)
