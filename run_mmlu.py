#!/usr/bin/env python3
"""
Measure MMLU for all models with the same procedure and the same readout as the
donation game.

  python run_mmlu.py --model mlx-community/Qwen3-14B-bf16 --n-per-subject 20
  python run_mmlu.py --table models.tsv --n-per-subject 20   # all enabled models in the table

Procedure:
  - n-per-subject questions drawn at random from each of the 57 subjects of the test
    split of cais/mmlu (fixed seed; the same questions for all models)
  - the order of the options is shuffled for each question (--no-shuffle to disable), so
    that position bias does not contribute to accuracy
  - 0-shot, with a closing sentence asking for an immediate answer (as in the donation game)
  - the log-probabilities of the continuations "[A]" .. "[D]" are compared and the largest
    is taken as the answer
  - outputs accuracy, accuracy by subject, the distribution of predicted options and the
    probability placed on the four options

Output:
  results/mmlu_v2.csv             model, n_items, accuracy, se, distribution of predictions,
                                  probability on the options
  results/mmlu_v2_by_subject.csv  accuracy by subject
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sbllm.backend import MLXScorer

CHOICES = ["A", "B", "C", "D"]

PROMPT = (
    "The following is a multiple choice question about {subject}.\n\n"
    "{question}\n"
    "A. {a}\n"
    "B. {b}\n"
    "C. {c}\n"
    "D. {d}\n\n"
    "Reply only with the letter of the correct choice between square brackets, without any explanation."
)
# The closing sentence has the same form as in the donation game (prompts_ir.FOOTER).


def read_table(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            c = line.split("\t")
            if c[0] == "repo":
                continue
            if c[6].strip() != "1":
                continue
            rows.append(c[0])
    return rows


def load_items(n_per_subject, seed=0, shuffle=True):
    """Draw questions from each subject of the test split of cais/mmlu."""
    from datasets import load_dataset

    ds = load_dataset("cais/mmlu", "all", split="test")
    by_sub = defaultdict(list)
    for r in ds:
        by_sub[r["subject"]].append(r)

    rng = random.Random(seed)
    items = []
    for sub in sorted(by_sub):
        pool = by_sub[sub]
        k = min(n_per_subject, len(pool))
        for r in rng.sample(pool, k):
            ch, ans = list(r["choices"]), int(r["answer"])
            if shuffle:
                # Shuffle the options of each question and update the position of the answer.
                # The same seed is used for all models, so the permutations are shared.
                perm = rng.sample(range(4), 4)
                ch = [r["choices"][j] for j in perm]
                ans = perm.index(int(r["answer"]))
            items.append(dict(subject=sub, question=r["question"],
                              choices=ch, answer=ans))
    return items


def build_prompt(it):
    return PROMPT.format(
        subject=it["subject"].replace("_", " "),
        question=it["question"].strip(),
        a=it["choices"][0], b=it["choices"][1],
        c=it["choices"][2], d=it["choices"][3],
    )


def score_model(repo, items, template="[{}]", system_prompt=None, verbose=True, paths="multi"):
    """Evaluate one model. Returns (n_correct, n_items, by-subject counts, prediction counts,
    sorted probabilities on the four options).

    paths="multi" (default, used in the paper): as in the donation game, probabilities are
      summed over 4 surface forms x 2 tokenizations (backend.path_set).
    paths="canonical": canonical tokenization of a single surface form ("[A]" etc.) only.
    """
    s = MLXScorer(repo, template=template, system_prompt=system_prompt)
    tok = s._tok

    if paths == "multi":
        cont = {c: s.path_set(c) for c in CHOICES}
    else:
        cont = {c: [tok.encode(template.format(c), add_special_tokens=False)] for c in CHOICES}
        lens = {c: len(v[0]) for c, v in cont.items()}
        if len(set(lens.values())) != 1 and verbose:
            print(f"  warning: candidates differ in number of tokens {lens};"
                  " length differences may bias the log-probabilities.")
    flat = [ids for c in CHOICES for ids in cont[c]]
    sizes = [len(cont[c]) for c in CHOICES]

    n_ok = 0
    vmass = []
    by_sub = defaultdict(lambda: [0, 0])
    pred_count = {c: 0 for c in CHOICES}
    t0 = time.time()

    for i, it in enumerate(items, 1):
        pids = s._prompt_ids(build_prompt(it))
        # The prompt is processed once and its KV cache is copied for each option (backend.py)
        vals = s.seq_logprobs(pids, flat)
        lp, k = {}, 0
        for c, m in zip(CHOICES, sizes):
            lp[c] = s._logsumexp(vals[k:k + m]); k += m
        vmass.append(math.exp(s._logsumexp(list(lp.values()))))
        pred = max(lp, key=lp.get)
        pred_count[pred] += 1
        ok = CHOICES.index(pred) == it["answer"]
        n_ok += ok
        by_sub[it["subject"]][0] += ok
        by_sub[it["subject"]][1] += 1

        if verbose and i % 100 == 0:
            el = time.time() - t0
            print(f"    {i}/{len(items)}  acc={n_ok/i:.3f}  "
                  f"{i/el:.1f} items/s  ETA {(len(items)-i)/(i/el)/60:.1f}min",
                  flush=True)

    vmass.sort()
    return n_ok, len(items), dict(by_sub), pred_count, vmass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="evaluate one model")
    ap.add_argument("--table", default=None, help="evaluate all enabled models in models.tsv")
    ap.add_argument("--n-per-subject", type=int, default=20,
                    help="questions per subject (57 subjects; 20 gives 1,140 questions)")
    ap.add_argument("--template", default="[{}]")
    ap.add_argument("--system-prompt", default="")
    ap.add_argument("--no-shuffle", dest="shuffle", action="store_false",
                    help="do not shuffle the options")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--paths", default="multi", choices=["multi", "canonical"],
                    help="multi = same readout as the donation game (default) / canonical")
    ap.add_argument("--out", default="results/mmlu_v2.csv",
                    help="output CSV (results/mmlu_v2.csv is used by compare_sbllm_ir.py)")
    args = ap.parse_args()

    if not args.model and not args.table:
        ap.error("either --model or --table is required")

    repos = [args.model] if args.model else read_table(args.table)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    out_sub = args.out.replace(".csv", "_by_subject.csv")

    # skip models already evaluated (resume)
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            for r in csv.DictReader(f):
                done.add(r["model"])
        print(f"skipping {len(done)} models already evaluated")

    print(f"readout: {args.paths}")
    print(f"loading MMLU ({args.n_per_subject} questions per subject, "
          f"options shuffled: {'yes' if args.shuffle else 'no'}) ...")
    items = load_items(args.n_per_subject, seed=args.seed, shuffle=args.shuffle)
    gold = {c: sum(1 for i in items if CHOICES[i["answer"]] == c) for c in CHOICES}
    print(f"  {len(items)} questions, {len({i['subject'] for i in items})} subjects")
    print(f"  distribution of correct positions {gold}\n")

    new_file = not os.path.exists(args.out)
    f_main = open(args.out, "a", newline="")
    w_main = csv.writer(f_main)
    if new_file:
        w_main.writerow(["model", "n_items", "n_correct", "accuracy", "se",
                         "n_per_subject", "seed", "shuffled",
                         "pred_A", "pred_B", "pred_C", "pred_D", "pred_skew",
                         "vmass_med", "vmass_p10", "paths"])
    new_sub = not os.path.exists(out_sub)
    f_sub = open(out_sub, "a", newline="")
    w_sub = csv.writer(f_sub)
    if new_sub:
        w_sub.writerow(["model", "subject", "n_correct", "n_items", "accuracy"])

    for repo in repos:
        if repo in done:
            continue
        print(f"########## {repo}")
        t0 = time.time()
        try:
            n_ok, n, by_sub, pc, vm = score_model(
                repo, items, template=args.template,
                system_prompt=(args.system_prompt or None), paths=args.paths)
        except Exception as e:
            print(f"  failed: {type(e).__name__}: {e}\n")
            continue
        acc = n_ok / n
        se = math.sqrt(acc * (1 - acc) / n)
        # skew of predictions: 0 if uniform, close to 1 if concentrated on one option
        pmax = max(pc.values()) / n
        skew = (pmax - 0.25) / 0.75
        print(f"  accuracy = {acc:.4f} +- {se:.4f}  ({n_ok}/{n})  "
              f"{(time.time()-t0)/60:.1f} min")
        print(f"  probability on [A]-[D]: median {vm[len(vm)//2]:.3f}  10th percentile {vm[len(vm)//10]:.3f}"
              + ("  <- answer format not followed" if vm[len(vm)//2] < 0.5 else ""))
        print(f"  predictions {pc}  skew {skew:.2f}"
              + ("  <- position bias remains" if skew > 0.3 else ""))
        print()
        w_main.writerow([repo, n, n_ok, round(acc, 5), round(se, 5),
                         args.n_per_subject, args.seed, int(args.shuffle),
                         pc["A"], pc["B"], pc["C"], pc["D"], round(skew, 4),
                         round(vm[len(vm) // 2], 4), round(vm[len(vm) // 10], 4), args.paths])
        f_main.flush()
        for sub, (k, m) in sorted(by_sub.items()):
            w_sub.writerow([repo, sub, k, m, round(k / m, 5)])
        f_sub.flush()

    f_main.close()
    f_sub.close()
    print(f"wrote {args.out}")
    print(f"wrote {out_sub}")


if __name__ == "__main__":
    main()
