#!/usr/bin/env bash
#
# Run the reputation-tracking task for the local models listed in models.tsv.
# Task: --ask judge, the target is not shown as a recipient, and one of the three
# actions of each individual is opposite to its majority action. The social and
# machine (non-social control) conditions use the same seeds.
#
# Two kinds of measurement:
#   main    N = 10 20 50 100 200, n_obs = 3 (1 opposite)
#   length  N = 20 with n_obs = 15 (5 opposite) and 30 (10 opposite). The number of
#           lines in the record equals that of main at N = 100 and 200 (the proportion
#           of opposite actions stays 1/3).
#
# Settings used in the paper:
#   bash run_nstar_ir.sh --n-sim 60
#   bash run_nstar_ir.sh --only "Qwen3-4B Qwen3-8B" --sizes "500 1000" --n-sim 60 \
#        --no-length --outdir results_ir/nstar_large
#   bash run_nstar_ir.sh --only "gemma-3-27b" --sizes "2000" --conds social --n-sim 30 \
#        --no-length --outdir results_ir/nstar_large
#   (the largest N and the number of seeds at large N depend on the context length and
#    memory available for each model; see the data in results_ir/nstar_large)
#
# Other options:
#   bash run_nstar_ir.sh --list
#   bash run_nstar_ir.sh --only Qwen3-4B --dry-run
#   --only / --exclude take space-separated substrings of the repository name.
#
# Output: $OUTDIR/<model>_main.jsonl, <model>_len15.jsonl, <model>_len30.jsonl
# An interrupted run resumes with the same command.

set -euo pipefail

TABLE=models.tsv
SIZES="10 20 50 100 200"
NSIM=30
OUTDIR=results_ir/nstar
LOGDIR=logs_ir
DO_LENGTH=1
CONDS="social machine"
DRY=0
LIST=0
FILTER_FAMILY=""
FILTER_REPO=""
EXCLUDE_REPO=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --family)    FILTER_FAMILY="$2"; shift 2 ;;
    --only)      FILTER_REPO="$2"; shift 2 ;;
    --exclude)   EXCLUDE_REPO="$2"; shift 2 ;;
    --sizes)     SIZES="$2"; shift 2 ;;
    --n-sim)     NSIM="$2"; shift 2 ;;
    --outdir)    OUTDIR="$2"; shift 2 ;;
    --no-length) DO_LENGTH=0; shift ;;
    --conds)     CONDS="$2"; shift 2 ;;
    --list)      LIST=1; shift ;;
    --dry-run)   DRY=1; shift ;;
    -h|--help)   sed -n '2,27p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 1 ;;
  esac
done

mkdir -p "$OUTDIR" "$LOGDIR"
ROWS=()
while IFS= read -r _line; do
  [[ -n "$_line" ]] && ROWS+=("$_line")
done < <(
  awk -F'\t' -v fam="$FILTER_FAMILY" -v rep="$FILTER_REPO" -v exc="$EXCLUDE_REPO" '
    /^[[:space:]]*#/ || /^[[:space:]]*$/ { next }
    $1 == "repo" { next }
    $7 != 1 { next }
    fam != "" && $2 != fam { next }
    rep != "" { n = split(rep, rr, " "); hit = 0
                for (i = 1; i <= n; i++) if (index($1, rr[i]) > 0) hit = 1
                if (!hit) next }
    exc != "" { n = split(exc, ex, " "); skip = 0
                for (i = 1; i <= n; i++) if (index($1, ex[i]) > 0) skip = 1
                if (skip) next }
    { print $1 "\t" $2 "\t" $4 "\t" $6 }
  ' "$TABLE"
)
[[ ${#ROWS[@]} -gt 0 ]] || { echo "no models selected" >&2; exit 1; }

echo "=================================================="
echo "conds: $CONDS"
echo "main: N = $SIZES, n_obs = 3   length: $([[ $DO_LENGTH -eq 1 ]] && echo 'N = 20, n_obs = 15, 30' || echo 'none')   seeds: $NSIM"
echo "models: ${#ROWS[@]}"
for r in "${ROWS[@]}"; do
  IFS=$'\t' read -r REPO FAM PB PREC <<< "$r"
  printf "  %-46s %-8s %6s B  %s\n" "$REPO" "$FAM" "$PB" "$PREC"
done
echo "=================================================="
[[ $LIST -eq 1 ]] && exit 0
echo "started: $(date)"

run() { echo "+ $*"; [[ $DRY -eq 1 ]] || "$@"; }
COMMON="--ask judge --no-target-recipient --conditions $CONDS --n-sim $NSIM"
START_ALL=$(date +%s)

for r in "${ROWS[@]}"; do
  IFS=$'\t' read -r REPO FAM PB PREC <<< "$r"
  TAG=$(basename "$REPO")
  echo "# $REPO   ($FAM, ${PB}B, $PREC)"
  T0=$(date +%s)
  run python run_ir.py --model "$REPO" $COMMON --sizes $SIZES --n-obs 3 --n-minority 1 \
      --out "$OUTDIR/${TAG}_main.jsonl" 2>&1 | tee "$LOGDIR/nstar_${TAG}_main.log"
  if [[ $DO_LENGTH -eq 1 ]]; then
    run python run_ir.py --model "$REPO" $COMMON --sizes 20 --n-obs 15 --n-minority 5 --no-sanity \
        --out "$OUTDIR/${TAG}_len15.jsonl" 2>&1 | tee "$LOGDIR/nstar_${TAG}_len15.log"
    run python run_ir.py --model "$REPO" $COMMON --sizes 20 --n-obs 30 --n-minority 10 --no-sanity \
        --out "$OUTDIR/${TAG}_len30.jsonl" 2>&1 | tee "$LOGDIR/nstar_${TAG}_len30.log"
  fi
  [[ $DRY -eq 0 ]] && echo "  elapsed $(( ($(date +%s) - T0) / 60 )) min"
done
echo "done  total $(( ($(date +%s) - START_ALL) / 60 )) min"
