#!/usr/bin/env python3
"""
Measure P(m) of the majority-following task of De Marzo et al. on a grid of group sizes
N and opinion imbalances m (sbllm/prompts.py), using the log-probability readout.

Examples:
  python run_pm.py --model mlx-community/Qwen3-4B-bf16 \
      --sizes 10 20 50 100 200 --n-sim 100 --out results_v2/Qwen3-4B-bf16_social.jsonl

  # counting condition (same lists, asking for the majority opinion)
  python run_pm.py --model mlx-community/Qwen3-4B-bf16 \
      --sizes 10 20 50 100 200 --n-sim 100 \
      --condition counting_named --out results_v2/Qwen3-4B-bf16_counting_named.jsonl

Raw log-probabilities are saved to JSONL; the temperature is applied in the analysis
(fit.py). Each line also stores the log-probability of the common leading tokens
(logp_prefix) and the number of prompt tokens (n_tokens). An interrupted run resumes with
the same command (finished (N, na, seed) are skipped).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sbllm.backend import MLXScorer

# Version of the readout written to each line (float32 readout, reproducible name order,
# Gemma 2 sliding-window patch, logp_prefix / n_tokens). Versions are not mixed in one file.
READOUT_VERSION = 2
from sbllm.prompts import build_counting_prompt, build_social_prompt, na_grid


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="mlx-community repository name or local path")
    p.add_argument("--sizes", type=int, nargs="+", default=[10, 20, 50, 100, 200])
    p.add_argument("--n-sim", type=int, default=100, help="number of samples per (N, m)")
    p.add_argument(
        "--grid",
        default="dense",
        choices=["dense", "original", "center"],
        help="dense = no unanimity, no collapsed points at small N / original = rounding of the original code / center = points near m = 0",
    )
    p.add_argument(
        "--condition",
        default="social",
        choices=["social", "counting", "counting_named", "counting_named_mf", "minority_named"],
        help="social and counting_named are used in the paper; see sbllm/prompts.py for the others",
    )
    p.add_argument("--header", default="prompt1", help="header of the social condition (prompt1 = main prompt of the original study)")
    p.add_argument("--exclude-self", action="store_true", help="remove the focal agent from the list")
    p.add_argument("--template", default=None,
                   help="surface form of the answer, e.g. '[{}]' (default) or '[ {} ]'")
    p.add_argument("--marginalize", action="store_true",
                   help="sum the probabilities over surface forms (four times the forward passes)")
    p.add_argument("--system-prompt", default="",
                   help="system prompt; empty (default) leaves it to the chat template")
    p.add_argument("--seed-base", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--no-sanity", action="store_true")
    p.add_argument("--paths", default="canonical", choices=["canonical", "multi"],
                   help="multi = sum over 4 surface forms x 2 tokenizations (see sbllm/backend.py)")
    p.add_argument("--no-gemma2-fix", action="store_true",
                   help="do not apply the Gemma 2 sliding-window patch")
    return p.parse_args()


def load_done(path: str, paths: str = "canonical") -> set[tuple]:
    done = set()
    if not os.path.exists(path):
        return done
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("readout_version") != READOUT_VERSION:
                sys.exit(f"{path} contains lines with readout_version={r.get('readout_version')}."
                         f" Do not mix versions in one file (use another --out).")
            if r.get("paths", "canonical") != paths:
                sys.exit(f"{path} contains lines with paths={r.get('paths', 'canonical')}."
                         f" Do not mix readouts in one file.")
            done.add((r["n"], r["na"], r["seed"], r["condition"]))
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
    print(f"template={scorer.template!r}  marginalize={scorer.marginalize}", flush=True)
    if scorer.model_type == "gemma2":
        print(f"gemma2 sliding-window patch: {'applied' if scorer.gemma2_patched else 'not applied'}", flush=True)
    print(f"system_prompt={args.system_prompt!r}  system_mode={scorer.system_mode}", flush=True)

    def build(n, na, seed):
        if args.condition == "social":
            return build_social_prompt(
                n, na, seed, header_key=args.header, exclude_self=args.exclude_self
            )
        if args.condition == "counting":
            return build_counting_prompt(n, na, seed, named=False)
        variant = {"counting_named": "default", "counting_named_mf": "mf",
                   "minority_named": "minority"}[args.condition]
        return build_counting_prompt(n, na, seed, named=True, variant=variant)

    if not args.no_sanity:
        probe = build(50, 45, 12345)
        top = scorer.sanity_check(probe.prompt, probe.first_opinion, probe.second_opinion)
        print("sanity check: top next tokens after the prompt ->", top, flush=True)
        if not any(t.strip().startswith("[") for t, _ in top):
            print("  warning: no '[' among the top tokens; the format may not be followed.", flush=True)
        r = scorer.score(probe.prompt, probe.first_opinion, probe.second_opinion)
        d = r.logit_first - r.logit_second
        print(f"  logp difference at m={probe.m:+.2f}: {d:+.2f}" + ("  OK" if d > 0 else "  CHECK"), flush=True)
        print(f"  valid mass {math.exp(r.log_valid_mass):.3f}  conditional {math.exp(r.log_cond_mass):.3f}"
              f"  prompt length {r.n_tokens} tokens", flush=True)

    done = load_done(args.out, args.paths)
    if done:
        print(f"skipping {len(done)} existing records", flush=True)

    grids = {n: na_grid(n, mode=args.grid) for n in args.sizes}
    for n in args.sizes:
        print(f"N={n}: Na={grids[n]}", flush=True)

    total = sum(len(grids[n]) for n in args.sizes) * args.n_sim
    count, t0 = 0, time.time()

    with open(args.out, "a") as fo:
        for n in args.sizes:
            for na in grids[n]:
                for s in range(args.n_sim):
                    seed = args.seed_base + hash((n, na, s)) % 1_000_000
                    item = build(n, na, seed)
                    count += 1
                    key = (item.n, item.na, item.seed, item.condition)
                    if key in done:
                        continue

                    r = scorer.score(item.prompt, item.first_opinion, item.second_opinion)
                    fo.write(
                        json.dumps(
                            {
                                "model": args.model,
                                "condition": item.condition,
                                "n": item.n,
                                "na": item.na,
                                "m": item.m,
                                "seed": item.seed,
                                "first_opinion": item.first_opinion,
                                "template": scorer.template if not scorer.marginalize else "marginalized",
                                "system_mode": scorer.system_mode,
                                "logit_first": r.logit_first,
                                "logit_second": r.logit_second,
                                "logp_prefix": r.logp_prefix,
                                "n_tokens": r.n_tokens,
                                "readout_version": READOUT_VERSION,
                                "paths": scorer.paths,
                                "gemma2_patched": scorer.gemma2_patched,
                            }
                        )
                        + "\n"
                    )
                    fo.flush()

                    if count % 10 == 0:
                        el = time.time() - t0
                        rate = count / el if el else 0
                        eta = (total - count) / rate if rate else 0
                        print(f"{count}/{total}  {rate:.1f}/s  ETA {eta/60:.1f}min", flush=True)

    print("done:", args.out)


if __name__ == "__main__":
    main()
