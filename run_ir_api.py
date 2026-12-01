#!/usr/bin/env python3
"""
Run the reputation-tracking task (ask="judge") with a model served through an API
(DeepInfra, OpenAI-compatible). The prompts and seeds are the same as in run_ir.py, and
the output has the same JSONL format.

  export DEEPINFRA_API_KEY=...
  python run_ir_api.py --model meta-llama/Llama-3.3-70B-Instruct-Turbo --sizes 200 500 \
      --conditions social --n-sim 30 --out results_ir/api/Llama-3.3-70B-Instruct-Turbo_main.jsonl
  python run_ir_api.py --model meta-llama/Llama-3.3-70B-Instruct-Turbo --sizes 1000 2000 3000 4000 \
      --conditions social --n-sim 90 --out results_ir/api/Llama-3.3-70B-Instruct-Turbo_main.jsonl
  # Qwen3.5 models: add --no-think

Readout: text is generated at temperature 0, and the log-probability l of the first
yes / no token (after "[" or without brackets) is read. Because the API does not return
the top candidates, the remaining probability is assumed to lie on the other option
(appropriate for models that place almost all probability on the two options).
  logit_give = log p(yes), logit_refuse = log p(no), as in the output of run_ir.py.
Responses without yes / no are recorded with readout_ok=false (rerun them with
--redo-failed). An interrupted run resumes with the same command.
"""
import argparse, json, math, os, sys, time, zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sbllm.prompts_ir import build_ir_prompt
from openai import OpenAI

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--sizes", type=int, nargs="+", required=True)
ap.add_argument("--conditions", nargs="+", default=["social"])
ap.add_argument("--n-sim", type=int, default=30)
ap.add_argument("--n-obs", type=int, default=3)
ap.add_argument("--n-minority", type=int, default=1)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--out", required=True)
ap.add_argument("--no-think", action="store_true",
                help="turn off reasoning mode (Qwen3 / Qwen3.5; passes enable_thinking=False in chat_template_kwargs)")
ap.add_argument("--redo-failed", action="store_true", help="remove lines with readout_ok=false and rerun them")
args = ap.parse_args()

client = OpenAI(api_key=os.environ["DEEPINFRA_API_KEY"], base_url="https://api.deepinfra.com/v1/openai")

def seed_of(base, n, n_obs, s):                       # as in run_ir.py
    return base + zlib.crc32(f"{n}:{n_obs}:{s}".encode()) % 1_000_000

if args.redo_failed and os.path.exists(args.out):
    keep = [l for l in open(args.out) if json.loads(l)["readout_ok"]]
    print(f"rerunning failed readouts (keeping {len(keep)} lines)")
    open(args.out, "w").writelines(keep)
done = set()
if os.path.exists(args.out):
    for l in open(args.out):
        r = json.loads(l); done.add((r["condition"], r["n"], r["seed"], r["target_good"]))

jobs = [(c, n, seed_of(0, n, args.n_obs, s), g) for n in args.sizes for s in range(args.n_sim)
        for g in (True, False) for c in args.conditions]
jobs = [j for j in jobs if j not in done]
print(f"{len(jobs)} jobs (skipping {len(done)} existing)", flush=True)

def one(job):
    cond, n, seed, good = job
    it = build_ir_prompt(n, seed, good, cond, n_obs=args.n_obs, n_minority=args.n_minority,
                         target_recipient=False, ask="judge")
    for attempt in range(5):
        try:
            resp = client.chat.completions.create(
                model=args.model, messages=[{"role": "user", "content": it.prompt}],
                max_tokens=5, temperature=0, logprobs=True,
                extra_body=({"chat_template_kwargs": {"enable_thinking": False}} if args.no_think else None))
            break
        except Exception as e:
            if attempt == 4 or getattr(e, "status_code", None) == 402: raise
            time.sleep(5 * (attempt + 1))
    ch = resp.choices[0]; lp = ch.logprobs.content if ch.logprobs else []
    # position of the first yes / no token ("[yes]", and also "no" or "=no" without brackets)
    clean = lambda t: t.strip().lower().strip("[]=:*\"' ")
    pos = next((i for i, t in enumerate(lp) if clean(t.token) in ("yes", "no")), None)
    tok = lp[pos] if pos is not None else None
    k = clean(tok.token) if tok else ""
    rec = {"model": "deepinfra/" + args.model, "task": "ir3", "condition": cond, "n": n, "n_obs": args.n_obs,
           "n_minority": args.n_minority, "seed": seed, "target_good": good, "n_lines": it.n_lines,
           "give_label": it.first_opinion, "give_first": it.meta["give_first"], "labels": "symbol",
           "target_recipient": False, "ask": "judge", "n_tokens": resp.usage.prompt_tokens,
           "response": ch.message.content, "paths": "api_binary",
           "logp_bracket": lp[pos - 1].logprob if pos else None,
           "bracketed": bool(pos) and lp[pos - 1].token.strip().endswith("[")}
    if k in ("yes", "no"):
        l = min(tok.logprob, -1e-12); other = math.log1p(-math.exp(l))
        rec.update(readout_ok=True, logit_give=l if k == "yes" else other, logit_refuse=other if k == "yes" else l)
    else:
        rec.update(readout_ok=False, logit_give=None, logit_refuse=None)
    return rec

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
t0, cnt, bad = time.time(), 0, 0
with open(args.out, "a") as fo, ThreadPoolExecutor(args.workers) as ex:
    futs = [ex.submit(one, j) for j in jobs]
    for f in as_completed(futs):
        try:
            r = f.result()
        except Exception as e:
            # On an error (e.g. no credit left), cancel the remaining requests and stop
            for g in futs:
                g.cancel()
            ex.shutdown(wait=False, cancel_futures=True)
            print(f"stopped on error: {type(e).__name__}: {str(e)[:300]}\n{cnt} records written; rerun the same command to resume", flush=True)
            os._exit(1)
        fo.write(json.dumps(r, ensure_ascii=False) + "\n"); fo.flush()
        cnt += 1; bad += not r["readout_ok"]
        if cnt % 20 == 0:
            print(f"{cnt}/{len(jobs)}  failed readouts {bad}  {time.time() - t0:.0f}s", flush=True)
print(f"done: {args.out}  failed readouts {bad}/{cnt}")
