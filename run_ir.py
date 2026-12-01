#!/usr/bin/env python3
"""
Measure reputation tracking in the donation game (indirect reciprocity) with a local MLX
model. See sbllm/prompts_ir.py for the prompts.

Example (settings of the paper; see run_nstar_ir.sh):
  python run_ir.py --model mlx-community/Qwen3-4B-bf16 --ask judge --no-target-recipient \
      --conditions social machine --sizes 10 20 50 100 200 --n-sim 60 \
      --n-obs 3 --n-minority 1 --out results_ir/nstar/Qwen3-4B-bf16_main.jsonl

  # record-length control (fixed N, longer record)
  python run_ir.py --model ... --ask judge --no-target-recipient --sizes 20 \
      --n-obs 15 --n-minority 5 --n-sim 60 --out results_ir/nstar/Qwen3-4B-bf16_len15.jsonl

For each seed, both a good and a bad target are scored (paired comparison). The social
and machine conditions use the same sequence of seeds. Raw log-probabilities are saved
to JSONL. An interrupted run resumes with the same command.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sbllm.backend import MLXScorer
from sbllm.prompts_ir import CONDITIONS, MAIN_CONDITIONS, build_ir_prompt

# Version tags written to each output line; runs with different tags are not mixed in one file
READOUT_VERSION = 2   # readout (float32, Gemma 2 patch, logp_prefix / n_tokens), as in run_pm.py
TASK = "ir3"         # version of the prompt design in sbllm/prompts_ir.py


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--sizes", type=int, nargs="+", default=[5, 10, 20, 50, 100, 200])
    p.add_argument("--n-obs", type=int, nargs="+", default=[3],
                   help="number of actions per individual; several values run all combinations (record-length control)")
    p.add_argument("--n-minority", type=int, default=1, help="number of actions per individual opposite to its majority action")
    p.add_argument("--ask", default="act", choices=["act", "judge"],
                   help="judge = ask whether the target supported others more often (yes/no); used in the paper")
    p.add_argument("--no-target-recipient", action="store_true",
                   help="do not show the target as a recipient (used in the paper)")
    p.add_argument("--labels", default="symbol", choices=["symbol", "word"],
                   help="answer format for --ask act (symbol: k/z, word: give/refuse, use/discard)")
    p.add_argument("--n-sim", type=int, default=50, help="number of seeds per (condition, N, n_obs); each seed gives a good and a bad target")
    p.add_argument("--conditions", nargs="+", default=list(MAIN_CONDITIONS), choices=list(CONDITIONS),
                   help="social and machine are used in the paper; *_inv reverse the action rule (--ask act only)")
    p.add_argument("--template", default=None)
    p.add_argument("--marginalize", action="store_true")
    p.add_argument("--system-prompt", default="")
    p.add_argument("--seed-base", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--no-sanity", action="store_true")
    p.add_argument("--paths", default="multi", choices=["canonical", "multi"],
                   help="tokenization paths of the answer (see sbllm/backend.py); multi is used in the paper")
    p.add_argument("--no-gemma2-fix", action="store_true")
    return p.parse_args()


def seed_of(base: int, n: int, n_obs: int, s: int) -> int:
    # Independent of Python's hash, so that seeds are reproducible across runs
    return base + zlib.crc32(f"{n}:{n_obs}:{s}".encode()) % 1_000_000


def load_done(path: str, paths: str) -> set[tuple]:
    done = set()
    if not os.path.exists(path):
        return done
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("readout_version") != READOUT_VERSION or r.get("task") != TASK:
                sys.exit(f"{path} contains lines with a different readout_version / task. Use another --out.")
            if r.get("paths") != paths:
                sys.exit(f"{path} contains lines with paths={r.get('paths')}. Do not mix readouts in one file.")
            done.add((r["condition"], r["n"], r["n_obs"], r["seed"], r["target_good"]))
    return done


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)

    print(f"loading {args.model} ...", flush=True)
    scorer = MLXScorer(
        args.model,
        system_prompt=(args.system_prompt or None),
        template=args.template,
        marginalize=args.marginalize,
        fix_gemma2=not args.no_gemma2_fix,
        paths=args.paths,
    )
    print(f"template={scorer.template!r}  paths={scorer.paths}  system={scorer.system_mode}", flush=True)
    if scorer.model_type == "gemma2":
        print(f"gemma2 sliding-window patch: {'applied' if scorer.gemma2_patched else 'not applied'}", flush=True)

    if not args.no_sanity:
        for cond in args.conditions:
            for good in (True, False):
                it = build_ir_prompt(10, 12345, good, cond, n_obs=3, n_minority=args.n_minority, labels=args.labels,
                                 target_recipient=not args.no_target_recipient, ask=args.ask)
                if good:
                    top = scorer.sanity_check(it.prompt, it.first_opinion, it.second_opinion)
                    print(f"[{cond}] top next tokens ->", top, flush=True)
                r = scorer.score(it.prompt, it.first_opinion, it.second_opinion)
                d = r.logit_first - r.logit_second
                ok = (d > 0) == (good != cond.endswith("_inv"))
                print(f"  [{cond}] N=10 target={'good' if good else 'bad '} logp(give)-logp(refuse)={d:+.2f}"
                      f"  {'OK' if ok else 'CHECK'}  valid mass {math.exp(r.log_valid_mass):.3f}"
                      + (f"  conditional {math.exp(r.log_cond_mass):.3f}" if scorer.paths == "canonical" else "")
                      + f"  {r.n_tokens} tokens", flush=True)

    done = load_done(args.out, args.paths)
    if done:
        print(f"skipping {len(done)} existing records", flush=True)

    jobs = [(c, n, k, s, g) for n in args.sizes for k in args.n_obs
            for s in range(args.n_sim) for g in (True, False) for c in args.conditions]
    total, count, t0 = len(jobs), 0, time.time()

    with open(args.out, "a") as fo:
        for cond, n, k, s, good in jobs:
            count += 1
            seed = seed_of(args.seed_base, n, k, s)
            if (cond, n, k, seed, good) in done:
                continue
            it = build_ir_prompt(n, seed, good, cond, n_obs=k, n_minority=args.n_minority, labels=args.labels,
                                 target_recipient=not args.no_target_recipient, ask=args.ask)
            r = scorer.score(it.prompt, it.first_opinion, it.second_opinion)
            fo.write(json.dumps({
                "model": args.model,
                "task": TASK,
                "condition": cond,
                "n": n,
                "n_obs": k,
                "n_minority": args.n_minority,
                "seed": seed,
                "target_good": good,
                "target_pos": it.target_pos,
                "n_lines": it.n_lines,
                "give_label": it.first_opinion,
                "give_first": it.meta["give_first"],
                "labels": args.labels,
                "target_recipient": not args.no_target_recipient,
                "ask": args.ask,
                "logit_give": r.logit_first,
                "logit_refuse": r.logit_second,
                "logp_prefix": r.logp_prefix,
                "n_tokens": r.n_tokens,
                "template": scorer.template if not scorer.marginalize else "marginalized",
                "system_mode": scorer.system_mode,
                "readout_version": READOUT_VERSION,
                "paths": scorer.paths,
                "gemma2_patched": scorer.gemma2_patched,
            }) + "\n")
            fo.flush()
            if count % 20 == 0:
                el = time.time() - t0
                rate = count / el if el else 0
                eta = (total - count) / rate if rate else 0
                print(f"{count}/{total}  N={n}  {rate:.2f}/s  ETA {eta/60:.1f}min", flush=True)

    print("done:", args.out)


if __name__ == "__main__":
    main()
