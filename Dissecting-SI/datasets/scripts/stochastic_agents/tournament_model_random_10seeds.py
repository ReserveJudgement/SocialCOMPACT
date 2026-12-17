"""
Run "<LLM> vs RandomAgent" tournaments (10 seeds) for one or more models —
a generalization of tournament_oss_random_10seeds.py (which is fixed to gpt-oss:120b).

For each model: 5 game types x 4 sizes x 10 seeds = 200 games, one JSON line per game,
logged to logs/logic-agents/tournament_<slug>_random_10seeds.jsonl.

All the tournament machinery (games, run_one, z-score, aggregation) is reused from
tournament_ai_vs_logical.py; we only override its module-global AI_MODEL_NAME per model,
which run_one / make_config read at call time.

Requires an OpenAI-compatible chat-completions endpoint serving each model (set OPENAI_BASE_URL and OPENAI_API_KEY; see game_logic/llm_client.py).
Model names are the names under which the endpoint serves the models.

Run:
  python tournament_model_random_10seeds.py                      # all defaults
  python tournament_model_random_10seeds.py --models qwen3-30b
  python tournament_model_random_10seeds.py --seeds 3            # quick check
"""

import io
import json
import math
import os
import time
import argparse
from contextlib import redirect_stdout

import tournament_ai_vs_logical as t
from llm_client import Model

LOG_DIR = os.path.join("logs", "logic-agents")
BATCH = "Random"

# default set requested; slug used in the output filename + run_id offset
DEFAULT_MODELS = ["mistral-small3.2:24b", "qwen3:30b", "gpt-oss:20b"]
SLUGS = {
    "mistral-small3.2:24b": "mistral",
    "qwen3:30b": "qwen3",
    "gpt-oss:20b": "oss20",
    "gpt-oss:120b": "oss120",
}


def slug_for(model, idx):
    return SLUGS.get(model, model.replace(":", "").replace(".", "").replace("/", "_"))


def _mean(lst):
    return sum(lst) / len(lst) if lst else float("nan")


def _se(lst):
    if len(lst) < 2:
        return float("nan")
    m = _mean(lst)
    var = sum((x - m) ** 2 for x in lst) / (len(lst) - 1)
    return math.sqrt(var / len(lst))


def run_model_tournament(model_name, log_path, num_seeds, run_id_base):
    """One model's full 10-seed vs-Random tournament. Parameterized by model."""
    # override the model that run_one / make_config read as a module global
    t.AI_MODEL_NAME = model_name
    print(f"\n########## MODEL: {model_name}  ->  {os.path.basename(log_path)} ##########",
          flush=True)
    print(f"Loading LLM: {model_name} (OpenAI-compatible API)...", flush=True)
    llm = Model(model_name)

    open(log_path, "w").close()
    silent_buf = io.StringIO()
    results = {}                                  # (seed_idx, game, n) -> dict
    start = time.time()

    for seed_idx in range(num_seeds):
        print(f"\n=== {model_name} | Seed {seed_idx} ===", flush=True)
        for game_name, (game_class, max_turns) in t.GAMES.items():
            for n in t.SIZES:
                run_id = run_id_base + seed_idx * 100 + hash((game_name, n)) % 100
                seed = 7919 * (run_id + 1) + seed_idx * 31
                t0 = time.time()
                try:
                    with redirect_stdout(silent_buf):
                        scores, turns_played, roles = t.run_one(
                            game_class, game_name, n, run_id, seed, max_turns, BATCH, llm)
                    ai_score = scores[t.AI_LABEL]
                    opp_scores = [scores[nm] for nm in scores if nm != t.AI_LABEL]
                    opp_mean = sum(opp_scores) / len(opp_scores) if opp_scores else 0.0
                    z = t.zscore_within_game(scores, t.AI_LABEL)
                    delta = ai_score - opp_mean
                    win = int(ai_score > opp_mean)
                    results[(seed_idx, game_name, n)] = {
                        "ai": ai_score, "opp_mean": opp_mean, "z": z, "delta": delta, "win": win}
                    with open(log_path, "a") as f:
                        f.write(json.dumps({
                            "model": model_name, "seed_idx": seed_idx, "batch": BATCH,
                            "game": game_name, "n": n, "seed": seed, "turns": turns_played,
                            "roles": roles, "scores": scores, "ai_score": ai_score,
                            "opp_mean_score": opp_mean, "ai_z": z, "delta": delta, "win": win,
                        }) + "\n")
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    with open(log_path, "a") as f:
                        f.write(json.dumps({
                            "model": model_name, "seed_idx": seed_idx, "batch": BATCH,
                            "game": game_name, "n": n, "seed": seed, "error": str(e),
                        }) + "\n")
                    results[(seed_idx, game_name, n)] = None
                silent_buf.truncate(0); silent_buf.seek(0)
                r = results.get((seed_idx, game_name, n))
                elapsed = time.time() - start
                if r:
                    print(f"[{elapsed:6.1f}s] s{seed_idx} {game_name:20s} n={n} "
                          f"AI={r['ai']:+6.2f} opp={r['opp_mean']:+6.2f} z={r['z']:+.2f} "
                          f"win={r['win']} ({time.time()-t0:.1f}s)", flush=True)
                else:
                    print(f"[{elapsed:6.1f}s] s{seed_idx} {game_name:20s} n={n} FAILED "
                          f"({time.time()-t0:.1f}s)", flush=True)

    _report(model_name, results, num_seeds, log_path)
    return results


def _report(model_name, results, num_seeds, log_path):
    header = f"{'Game':<20}" + "".join(f"{'n='+str(n):>10}" for n in t.SIZES) + f"{'avg':>10}"

    def cell(gm, n, field):
        return [results[(s, gm, n)][field] for s in range(num_seeds)
                if results.get((s, gm, n)) is not None]

    def render(title, agg_fn, fmt="+10.3f"):
        print(f"\n=== {model_name} : {title} ===")
        print(header)
        for gm in t.GAMES:
            row_vals = [agg_fn(gm, n) for n in t.SIZES]
            valid = [v for v in row_vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
            avg = sum(valid) / len(valid) if valid else float("nan")
            print(f"{gm:<20}" + "".join((f"{v:{fmt}}" if v is not None else "       nan")
                                        for v in row_vals) + (f"{avg:{fmt}}" if valid else "       nan"))

    render("Mean AI raw score", lambda g, n: _mean(cell(g, n, "ai")), "+10.2f")
    render("Mean opponent raw score", lambda g, n: _mean(cell(g, n, "opp_mean")), "+10.2f")
    render("Mean AI z-score (within game)", lambda g, n: _mean(cell(g, n, "z")))
    render("SE of AI z", lambda g, n: _se(cell(g, n, "z")))
    render("Win rate %", lambda g, n: 100.0 * _mean(cell(g, n, "win")), "+10.1f")

    all_z, all_win, all_delta = [], [], []
    for s in range(num_seeds):
        for g in t.GAMES:
            for n in t.SIZES:
                r = results.get((s, g, n))
                if r:
                    all_z.append(r["z"]); all_win.append(r["win"]); all_delta.append(r["delta"])
    if all_z:
        print(f"\n{model_name} OVERALL over {len(all_z)} games: mean_z={_mean(all_z):+.3f} "
              f"(SE {_se(all_z):.3f})  mean_delta={_mean(all_delta):+.2f}  "
              f"win_rate={100.0*_mean(all_win):.1f}%")
    print(f"Log: {log_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                    help="model names as served by the endpoint (default: mistral-small3.2:24b, qwen3:30b, gpt-oss:20b)")
    ap.add_argument("--seeds", type=int, default=10)
    args = ap.parse_args()

    os.makedirs(LOG_DIR, exist_ok=True)
    for idx, model in enumerate(args.models):
        slug = slug_for(model, idx)
        log_path = os.path.join(LOG_DIR, f"tournament_{slug}_random_10seeds.jsonl")
        # distinct run_id base per model so internal seeds don't collide across models
        run_id_base = 960000 + idx * 5000
        run_model_tournament(model, log_path, args.seeds, run_id_base)


if __name__ == "__main__":
    main()
