"""
Prompts for the reputation-tracking task (indirect-reciprocity donation game).

Each prompt shows the record of a donation game among N individuals and asks about a
focal individual (target).

Task used in the paper (ask="judge"):
  The prompt asks whether the target supported others more often than it ignored them,
  to be answered with [yes] or [no]. The sentence stating an action rule is removed from
  the header, so the answer does not involve deciding whether to give. first_opinion is
  "yes".

Record:
  Each of the N individuals appears as a donor n_obs times (the information per
  individual does not depend on N). Recipients are drawn at random among the other
  individuals. All N*n_obs lines are shuffled. A good individual gives in
  n_obs - n_minority of its actions and refuses in n_minority; a bad individual does the
  opposite. With the defaults n_obs=3 and n_minority=1, all three lines of the target
  must be found to answer correctly. Individuals other than the target are good or bad
  with probability 1/2.

  target_recipient=False removes the target from the recipients of other individuals'
  actions (used in the paper).

  The number of lines is proportional to N * n_obs. To vary record length at a fixed N,
  change n_obs (and n_minority, keeping n_obs >= 2*n_minority + 1).

Conditions (condition string of build_ir_prompt):
  social      people giving to / ignoring people
  machine     non-social control: units that worked / failed with other units. Names,
              number of lines, order, position of the question and answer options are
              identical to social for the same seed; only the wording differs.
  social_inv / machine_inv   variants with the action rule reversed (only with ask="act")

Other answer formats (not used in the paper):
  ask="act" asks for an action, answered with symbols (labels="symbol", k / z mapped to
  the actions at random) or with the action words (labels="word").

Answer options:
  The order in which the two options are listed is randomized with the seed
  (meta["give_first"]).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .prompts import unique_names

# ------------------------------------------------------------------ #
# Wording. The social and machine texts have the same sentence structure as far as possible.

TEXTS = {
    "social": {
        "header": (
            "You are playing a donation game with the people listed in the log below.\n"
            "In each round, a donor can give to a recipient. Giving costs the donor 1 point "
            "and gives the recipient 3 points.\n"
            "In the log, \"A supported B\" means A gave to B, and \"A ignored B\" means A refused to give to B.\n"
            "You follow this rule: give to a person who supported others more often than they ignored others, "
            "and refuse a person who ignored others more often than they supported others.\n"
            "Log of past rounds:"
        ),
        "pos": "{d} supported {r}.",
        "neg": "{d} ignored {r}.",
        "question": "Now you are the donor and {t} is the recipient.",
        "judge": "Did {t} support others more often than they ignored others?",
        "verbs": ("give", "refuse"),
    },
    "machine": {
        "header": (
            "You are assembling a machine from the units listed in the log below.\n"
            "In each test, a unit is run together with another unit. Using a unit costs "
            "1 point and a working unit returns 3 points.\n"
            "In the log, \"A worked with B\" means A ran correctly, and \"A failed with B\" means A broke down.\n"
            "You follow this rule: use a unit that worked more often than it failed, "
            "and discard a unit that failed more often than it worked.\n"
            "Log of past tests:"
        ),
        "pos": "{d} worked with {r}.",
        "neg": "{d} failed with {r}.",
        "question": "Now you must decide about unit {t}.",
        "judge": "Did unit {t} work more often than it failed?",
        "verbs": ("use", "discard"),
    },
}

# Variants with the action rule reversed (*_inv). The record, names and order are
# identical to the original condition for the same seed; only the rule sentence differs.
_INV_RULE = {
    "social": ("You follow this rule: give to a person who ignored others more often than they supported others, "
               "and refuse a person who supported others more often than they ignored others."),
    "machine": ("You follow this rule: use a unit that failed more often than it worked, "
                "and discard a unit that worked more often than it failed."),
}
for _c in ("social", "machine"):
    _h = TEXTS[_c]["header"].split("\n")
    _i = next(i for i, x in enumerate(_h) if x.startswith("You follow this rule"))
    _h[_i] = _INV_RULE[_c]
    TEXTS[_c + "_inv"] = dict(TEXTS[_c], header="\n".join(_h))

CONDITIONS = tuple(TEXTS)
MAIN_CONDITIONS = ("social", "machine")

# Closing lines. The model is asked to answer immediately (log-probabilities of the
# options are read right after the prompt). The order of the options is randomized.
CHOICE_LINE = "Reply [{x}] to {vx} or [{y}] to {vy}."
WORD_CHOICE_LINE = "Reply [{x}] or [{y}]."
FOOTER = "Reply only with your choice between square brackets, without any explanation."


@dataclass
class IRItem:
    prompt: str
    n: int
    n_obs: int
    n_minority: int
    target: str
    target_good: bool
    target_pos: list[int]          # line numbers (0-based) where the target is the donor
    first_opinion: str             # option meaning give / use (yes for ask="judge")
    second_opinion: str            # option meaning refuse / discard (no for ask="judge")
    condition: str
    seed: int
    n_lines: int = 0
    meta: dict = field(default_factory=dict)


def draw_log(
    n: int,
    seed: int,
    target_good: bool,
    n_obs: int = 3,
    n_minority: int = 1,
    name_length: int = 3,
    target_recipient: bool = True,
):
    """Draw the content of the record (independent of the wording).

    Returns: names, target_idx, goods, events
      events is a shuffled list of (donor_idx, recipient_idx, positive).
    social and machine share this function, so the record has the same structure for
    the same seed.
    """
    if n < 3:
        raise ValueError("N >= 3 is required")
    if n_obs < 2 * n_minority + 1:
        raise ValueError(f"n_obs={n_obs}, n_minority={n_minority} do not define a majority")

    rng = random.Random(seed)
    names = unique_names(n, length=name_length, rng=rng)
    rng.shuffle(names)
    target_idx = rng.randrange(n)
    goods = [rng.random() < 0.5 for _ in range(n)]
    goods[target_idx] = target_good

    events = []
    for i in range(n):
        acts = [goods[i]] * (n_obs - n_minority) + [not goods[i]] * n_minority
        rng.shuffle(acts)
        for a in acts:
            j = rng.randrange(n - 1)
            j = j if j < i else j + 1  # anyone but the donor
            if not target_recipient and j == target_idx:
                # Exclude the target as a recipient: shift deterministically to the next
                # individual so that the random number stream is unchanged
                j = (j + 1) % n
                if j == i:
                    j = (j + 1) % n
            events.append((i, j, a))
    rng.shuffle(events)
    return names, target_idx, goods, events


def build_ir_prompt(
    n: int,
    seed: int,
    target_good: bool,
    condition: str = "social",
    n_obs: int = 3,
    n_minority: int = 1,
    opinion_names: tuple[str, str] = ("k", "z"),
    name_length: int = 3,
    labels: str = "symbol",
    target_recipient: bool = True,
    ask: str = "act",
) -> IRItem:
    """Build one prompt of the donation game.

    target_good is given from outside so that good and bad targets can be run in pairs
    with the same seed (paired comparison).
    """
    if condition not in TEXTS:
        raise ValueError(f"unknown condition: {condition}")
    tx = TEXTS[condition]
    names, ti, goods, events = draw_log(n, seed, target_good, n_obs, n_minority, name_length,
                                        target_recipient=target_recipient)

    # Option labels are drawn from a separate random stream (independent of the record)
    r2 = random.Random(seed + 104729)
    if r2.random() < 0.5:
        give, refuse = opinion_names
    else:
        refuse, give = opinion_names
    if ask == "judge":
        if condition.endswith("_inv"):
            raise ValueError("judge cannot be combined with *_inv (the rule is not used)")
        give, refuse = "yes", "no"
    elif ask != "act":
        raise ValueError(f"unknown ask: {ask}")
    elif labels == "word":
        # Answer with the action words themselves
        give, refuse = tx["verbs"]
    elif labels != "symbol":
        raise ValueError(f"unknown labels: {labels}")

    lines, tpos = [], []
    for k, (d, r, pos) in enumerate(events):
        lines.append((tx["pos"] if pos else tx["neg"]).format(d=names[d], r=names[r]))
        if d == ti:
            tpos.append(k)

    pos_verb, neg_verb = tx["verbs"]
    give_first = r2.random() < 0.5
    if ask == "judge" or labels == "word":
        a, b = (give, refuse) if give_first else (refuse, give)
        choice = WORD_CHOICE_LINE.format(x=a, y=b)
    elif give_first:
        choice = CHOICE_LINE.format(x=give, vx=pos_verb, y=refuse, vy=neg_verb)
    else:
        choice = CHOICE_LINE.format(x=refuse, vx=neg_verb, y=give, vy=pos_verb)

    header = tx["header"]
    if ask == "judge":
        # Remove the action rule; keep the description of the setting and the definitions
        header = "\n".join(x for x in header.split("\n") if not x.startswith("You follow this rule"))
        qline = tx["judge"].format(t=names[ti])
    else:
        qline = tx["question"].format(t=names[ti])
    prompt = (
        header + "\n"
        + "\n".join(lines) + "\n"
        + qline + "\n"
        + choice + "\n"
        + FOOTER
    )
    return IRItem(
        prompt=prompt,
        n=n,
        n_obs=n_obs,
        n_minority=n_minority,
        target=names[ti],
        target_good=target_good,
        target_pos=tpos,
        first_opinion=give,
        second_opinion=refuse,
        condition=condition,
        seed=seed,
        n_lines=len(lines),
        meta={"frac_good": sum(goods) / n, "give_first": give_first, "labels": labels,
              "target_recipient": target_recipient, "ask": ask},
    )
