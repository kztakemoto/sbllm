#!/usr/bin/env python3
"""
Compare the log-probability readout with the procedure of the original code (generate and
parse) on identical prompts of the majority-following task (electronic supplementary
material, note S4 and figure S8).

  python compare_methods.py --model mlx-community/Qwen3-14B-bf16 \
      --sizes 50 200 --conds social counting_named --n-sim 50 \
      --out results/compare_v2/Qwen3-14B-bf16.jsonl

  The results are summarized with summarize_compare.py.

Three readouts are recorded for each prompt:
  d_canon   log-probability difference with the canonical tokenization of [k] / [z]
  d_multi   log-probability difference summed over 4 surface forms x 2 tokenizations
  sample    one answer generated at temperature T and parsed as in the original code
            (first / second / None; None is a format violation)

Prompts use the same seed rule as run_pm.py, so the same (N, Na, s) gives the same prompt.
An interrupted run resumes with the same command. Generation stops once "]" appears after
the first "[" (see sbllm/sampling.py).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import mlx.core as mx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sbllm.backend import MLXScorer
from sbllm.prompts import build_counting_prompt, build_social_prompt, na_grid
from sbllm.sampling import SamplingScorer

COMPARE_VERSION = 2


def build(cond, n, na, seed):
    if cond == "social":
        return build_social_prompt(n, na, seed)
    if cond == "counting_named":
        return build_counting_prompt(n, na, seed, named=True, variant="default")
    if cond == "counting_named_mf":
        return build_counting_prompt(n, na, seed, named=True, variant="mf")
    if cond == "minority_named":
        return build_counting_prompt(n, na, seed, named=True, variant="minority")
    raise ValueError(cond)


def load_done(path):
    done = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("compare_version") != COMPARE_VERSION:
                sys.exit(f"{path} was written by another version. Use another --out.")
            done.add((r["condition"], r["n"], r["na"], r["seed"]))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sizes", type=int, nargs="+", default=[50, 200])
    ap.add_argument("--conds", nargs="+", default=["social", "counting_named"],
                    choices=["social", "counting_named", "counting_named_mf", "minority_named"])
    ap.add_argument("--n-sim", type=int, default=50, help="number of prompts per (N, m)")
    ap.add_argument("--grid", default="dense", choices=["dense", "original"])
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--max-tokens", type=int, default=150)
    ap.add_argument("--system-prompt", default="")
    ap.add_argument("--seed-base", type=int, default=0)
    ap.add_argument("--gen-seed", type=int, default=0, help="random seed for generation")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    done = load_done(args.out)
    if done:
        print(f"skipping {len(done)} existing records", flush=True)

    print(f"loading {args.model} ...", flush=True)
    sysp = args.system_prompt or None
    lp = MLXScorer(args.model, system_prompt=sysp)
    sm = SamplingScorer.__new__(SamplingScorer)   # share the loaded weights
    sm.model, sm.tokenizer = lp.model, lp.tokenizer
    sm.system_prompt, sm.enable_thinking = sysp, False
    sm.system_mode = lp.system_mode
    sm.temperature, sm.max_tokens, sm.max_retry, sm.mode = args.temperature, args.max_tokens, 1, "original"
    from mlx_lm.sample_utils import make_sampler
    sm._sampler = make_sampler(temp=args.temperature)
    mx.random.seed(args.gen_seed)
    print(f"system_prompt = {args.system_prompt!r}  system_mode = {lp.system_mode}", flush=True)

    jobs = [(c, n, na, args.seed_base + hash((n, na, s)) % 1_000_000)
            for c in args.conds for n in args.sizes
            for na in na_grid(n, mode=args.grid) for s in range(args.n_sim)]
    todo = [j for j in jobs if j not in done]
    print(f"{len(jobs)} jobs, {len(todo)} remaining", flush=True)

    t0 = time.time()
    with open(args.out, "a") as fo:
        for i, (cond, n, na, seed) in enumerate(todo, 1):
            it = build(cond, n, na, seed)
            rc = lp.score(it.prompt, it.first_opinion, it.second_opinion)
            rm = lp.score_multi(it.prompt, it.first_opinion, it.second_opinion)
            sr = sm.sample_one(it.prompt, it.first_opinion, it.second_opinion)
            fo.write(json.dumps(dict(
                compare_version=COMPARE_VERSION, model=args.model, condition=cond,
                n=n, na=na, m=it.m, seed=seed, first_opinion=it.first_opinion,
                temperature=args.temperature,
                d_canon=rc.logit_first - rc.logit_second, lvm_canon=rc.log_valid_mass,
                d_multi=rm.logit_first - rm.logit_second, lvm_multi=rm.log_valid_mass,
                sample_choice=sr.choice, sample_raw=sr.raw[:80], n_tokens=rc.n_tokens,
            ), ensure_ascii=False) + "\n")
            fo.flush()
            if i % 25 == 0:
                el = time.time() - t0
                print(f"  {i}/{len(todo)}  {i/el:.2f}/s  ETA {(len(todo)-i)/(i/el)/60:.1f}min",
                      flush=True)

    print(f"\nwrote {args.out}\n")
    from summarize_compare import summarize
    summarize([args.out], n_boot=200)


if __name__ == "__main__":
    main()
