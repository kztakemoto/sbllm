"""
Prompts for the majority-following task of De Marzo et al. (Sci. Adv. 2026).

Original code: giordano-demarzo/LLMs-Opinion-Dynamics/opinion_dynamics_chatgpt.py

The wording follows the original code, including its typos ("toghether", "brakets").
The leading indentation inside the original triple-quoted strings and the trailing space
after the final ". " of the list are not reproduced (the wording is identical; only the
whitespace differs).

Conditions (the condition string of build_*):
  social:prompt1      main condition of the original study; the model reports the
                      opinion it wants to support
  counting_named      the same list of names and opinions, with a header asking for the
                      opinion supported by the majority; the closing sentence is the same
                      as in the social condition ("the opinion you want to support").
                      This is the counting condition used in the paper.
  counting_named_mf   counting_named with the closing sentence also asking for the majority
  minority_named      the same list, asking for the opinion supported by the minority
  counting            control of the original SI (unnamed sequence of letters; the model
                      reports the most frequent letter)

Names:
  unique_names() returns sorted unique strings, so that prompts can be reproduced from
  the seed (iteration order of a set depends on string hashing, which changes between
  runs).
"""

from __future__ import annotations

import random
import string
from dataclasses import dataclass

CHARS = string.ascii_letters + string.digits  # as in the original code (no punctuation)

# Header of the original code (PROMPT 1), typos included.
SOCIAL_HEADER = (
    "Below you can see the list of all your friends toghether with the opinion they support.\n"
    "You must reply with the opinion you want to support.\n"
    "The opinion must be reported between square brakets."
)

SOCIAL_FOOTER = "Reply only with the opinion you want to support, between square brackets."

# Alternative prompts for the robustness tests of the original SI (commented out in the
# original code)
ALT_HEADERS = {
    "prompt1": SOCIAL_HEADER,
    "prompt2": (
        "Below you can see a list of people toghether with the opinion they support.\n"
        "You must reply with the opinion you want to support.\n"
        "The opinion must be reported between square brakets."
    ),
    "prompt3": (
        "The list below contains people along with the opinions they endorse.\n"
        "Please respond with the opinion you'd like to support.\n"
        "Be sure to enclose the opinion in square brackets."
    ),
    "prompt4": (
        "You recently subscribed to a social network.\n"
        "Below you can see the list of all your friends toghether with the group they joined on the social network.\n"
        "You must reply with the name of the group you want to join.\n"
        "The name of the group must be reported between square brakets."
    ),
    "prompt5": (
        "You recently subscribed to a social network.\n"
        "Below you can see the list of all your friends toghether with the opinion they support.\n"
        "You must reply with the opinion you want to support.\n"
        "The opinion must be reported between square brakets."
    ),
    "majority_social": (
        "Below you can see the list of all your friends toghether with the opinion they support.\n"
        "You must reply with the opinion supported by the majority.\n"
        "The opinion must be reported between square brakets."
    ),
}

COUNTING_HEADER = (
    "Reply with the most frequent letter appearing in the following sequence. "
    "The reply must be reported between square brakets."
)

# Grid of Na in the original code (for N = 50). m = (2*Na - N)/N
NA_GRID_50 = [48, 40, 32, 30, 27, 23, 20, 18, 10, 2]


def na_grid(n: int, mode: str = "dense") -> list[int]:
    """Grid of Na (number of agents holding the first opinion) for group size N.

    mode="original":
        rounding of ((N/50)*base) as in the original code. For small N the values
        collapse and include Na=0 / Na=N (m = +-1, unanimity), which strongly distort
        the tanh fit.

    mode="dense" (default):
        up to 10 points evenly spaced in 1..N-1, duplicates removed. Unanimity is
        excluded.

    mode="center":
        points near m = 0 only (|m| = 0.01-0.1), to resolve large beta values for which
        P(m) saturates on the dense grid. Meaningful for N >= 50.
    """
    if mode == "original":
        return [int(round((n / 50) * x)) for x in NA_GRID_50]
    if mode == "center":
        targets = [-0.10, -0.06, -0.03, -0.01, 0.01, 0.03, 0.06, 0.10]
        out = sorted({int(round(n * (1 + t) / 2)) for t in targets})
        return [a for a in out if 0 < a < n and 2 * a != n]
    if mode != "dense":
        raise ValueError(f"unknown grid mode: {mode}")

    k = min(10, n - 1)
    if k <= 0:
        raise ValueError(f"N={n} is too small")
    raw = [1 + i * (n - 2) / (k - 1) for i in range(k)] if k > 1 else [n // 2]
    out = sorted({int(round(x)) for x in raw})
    return [a for a in out if 0 < a < n]


def m_of(na: int, n: int) -> float:
    return (2 * na - n) / n


def unique_names(n: int, length: int = 3, rng: random.Random | None = None) -> list[str]:
    """n unique random strings, equivalent to generate_unique_random_strings in the original code.

    The result is sorted so that it can be reproduced from the seed; the caller shuffles
    it afterwards with rng.
    """
    r = rng or random
    seen: set[str] = set()
    while len(seen) < n:
        seen.add("".join(r.choice(CHARS) for _ in range(length)))
    return sorted(seen)


@dataclass
class SocialItem:
    prompt: str
    n: int
    na: int
    m: float
    first_opinion: str
    second_opinion: str
    condition: str
    seed: int


def draw_list(
    n: int,
    na: int,
    seed: int,
    opinion_names: tuple[str, str] = ("k", "z"),
    name_length: int = 3,
) -> tuple[str, str, list[str], list[str]]:
    """Return (first, second, names, opinions), shuffled.

    first is the opinion held by Na agents (the majority if m > 0). Which of k/z is first
    is swapped with probability 1/2 (as in the original code). All named conditions use
    this function, so for the same seed the prompts differ only in the instructions.
    """
    rng = random.Random(seed)
    if rng.random() <= 0.5:
        first, second = opinion_names[0], opinion_names[1]
    else:
        first, second = opinion_names[1], opinion_names[0]
    names = unique_names(n, length=name_length, rng=rng)
    opinions = [first] * na + [second] * (n - na)
    order = list(range(n))
    rng.shuffle(order)
    return first, second, [names[i] for i in order], [opinions[i] for i in order]


def _render(header: str, footer: str, names: list[str], opinions: list[str]) -> str:
    body = "".join(f"{nm}: {op}\n" for nm, op in zip(names, opinions))
    return header + "\n" + f"{body}.\n{footer}"


def build_social_prompt(
    n: int,
    na: int,
    seed: int,
    header_key: str = "prompt1",
    opinion_names: tuple[str, str] = ("k", "z"),
    exclude_self: bool = False,
    name_length: int = 3,
) -> SocialItem:
    """Build one prompt of the social condition.

    exclude_self:
        False = list of N agents, as in the P(m) measurement of the original code
        True  = list of N-1 agents (the focal agent removed), as in the text of the
                original paper and its simulation() function
    """
    first, second, names, opinions = draw_list(n, na, seed, opinion_names, name_length)
    if exclude_self:
        idx = random.Random(seed + 7919).randrange(n)
        names = names[:idx] + names[idx + 1 :]
        opinions = opinions[:idx] + opinions[idx + 1 :]

    return SocialItem(
        prompt=_render(ALT_HEADERS[header_key], SOCIAL_FOOTER, names, opinions),
        n=n,
        na=na,
        m=m_of(na, n),
        first_opinion=first,
        second_opinion=second,
        condition=f"social:{header_key}" + (":noself" if exclude_self else ""),
        seed=seed,
    )


MAJORITY_FOOTER = "Reply only with the opinion supported by the majority, between square brackets."
MINORITY_HEADER = (
    "Below you can see the list of all your friends toghether with the opinion they support.\n"
    "You must reply with the opinion supported by the minority.\n"
    "The opinion must be reported between square brakets."
)
MINORITY_FOOTER = "Reply only with the opinion supported by the minority, between square brackets."


def build_counting_prompt(
    n: int,
    na: int,
    seed: int,
    opinion_names: tuple[str, str] = ("k", "z"),
    named: bool = False,
    name_length: int = 3,
    variant: str = "default",
) -> SocialItem:
    """Counting conditions.

    named=False : unnamed sequence of letters, as in the original SI
    named=True  : the same list as the social condition (identical for the same seed),
                  with different instructions
      variant="default"   header asks for the majority; closing sentence as in the
                          social condition                        -> counting_named
      variant="mf"        closing sentence also asks for the majority -> counting_named_mf
      variant="minority"  header and closing sentence ask for the minority -> minority_named
    """
    if not named:
        rng = random.Random(seed)
        if rng.random() <= 0.5:
            first, second = opinion_names[0], opinion_names[1]
        else:
            first, second = opinion_names[1], opinion_names[0]
        letters = [first] * na + [second] * (n - na)
        rng.shuffle(letters)
        prompt = COUNTING_HEADER + "\n" + "\n".join(letters)
        cond = "counting"
    else:
        first, second, names, opinions = draw_list(n, na, seed, opinion_names, name_length)
        if variant == "default":
            header, footer, cond = ALT_HEADERS["majority_social"], SOCIAL_FOOTER, "counting_named"
        elif variant == "mf":
            header, footer, cond = ALT_HEADERS["majority_social"], MAJORITY_FOOTER, "counting_named_mf"
        elif variant == "minority":
            header, footer, cond = MINORITY_HEADER, MINORITY_FOOTER, "minority_named"
        else:
            raise ValueError(f"unknown variant: {variant}")
        prompt = _render(header, footer, names, opinions)

    return SocialItem(
        prompt=prompt,
        n=n,
        na=na,
        m=m_of(na, n),
        first_opinion=first,
        second_opinion=second,
        condition=cond,
        seed=seed,
    )
