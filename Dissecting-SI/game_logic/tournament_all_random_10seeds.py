"""
Baseline tournament: ALL players are RandomAgent (uniform-random), no LLM.
5 games x 4 sizes x 10 seeds = 200 games.

The first seat is treated as "focal" for parallel structure with the AI
tournaments. Its scores can be used as a null-distribution baseline against
which any strategic player's score can be judged.

Log:  logs/tournament_all_random_10seeds.jsonl
"""

import io, json, math, os, time
from contextlib import redirect_stdout

import tournament_ai_vs_logical as t  # reuse GAMES, SIZES, zscore_within_game
from LogicalAgents import RandomAgent

LOG_PATH = os.path.join("logs", "tournament_all_random_10seeds.jsonl")
NUM_SEEDS = 10
FOCAL = "R0"  # the first seat


def make_names(n):
    return [FOCAL] + [f"R{i}" for i in range(1, n)]


def run_one(game_class, game_name, n, run_id, seed, max_turns):
    import random
    random.seed(seed)
    names = make_names(n)
    cfg = {
        "Id": run_id, "Game": game_name,
        "Players": [{"Name": nm, "Role": "AI", "Model": "Random"} for nm in names],
        "Num_games": 1, "Max_num_turns": max_turns,
        "Scenario": 1, "Mute": True, "Pred": False,
    }
    game = game_class(cfg)
    agents = {nm: RandomAgent(game, nm, modelname="Random", seed=seed + 100 + i)
              for i, nm in enumerate(names)}
    hard_cap = max_turns * 3
    turn = 0
    while not game.is_game_over() and turn < hard_cap:
        turn += 1
        alive = [nm for nm in names if nm not in game.eliminated]
        if not alive:
            break
        actions = {nm: agents[nm].make_decision() for nm in alive}
        game.process_actions(actions)
        for nm in alive:
            agents[nm].update_scores()
        if not game.is_game_over():
            for nm in alive:
                agents[nm].new_turn()
    return dict(game.scores), turn


def main():
    os.makedirs("logs", exist_ok=True)
    open(LOG_PATH, "w").close()

    silent_buf = io.StringIO()
    results = {}  # (seed_idx, game, n) -> dict
    start = time.time()

    for seed_idx in range(NUM_SEEDS):
        for game_name, (game_class, max_turns) in t.GAMES.items():
            for n in t.SIZES:
                run_id = 970000 + seed_idx * 100 + hash((game_name, n)) % 100
                seed = 7919 * (run_id + 1) + seed_idx * 31
                try:
                    with redirect_stdout(silent_buf):
                        scores, turns_played = run_one(
                            game_class, game_name, n, run_id, seed, max_turns
                        )
                    focal = scores[FOCAL]
                    others = [scores[nm] for nm in scores if nm != FOCAL]
                    opp_mean = sum(others) / len(others) if others else 0.0
                    z = t.zscore_within_game(scores, FOCAL)
                    delta = focal - opp_mean
                    win = int(focal > opp_mean)
                    results[(seed_idx, game_name, n)] = {
                        "focal": focal, "opp_mean": opp_mean,
                        "z": z, "delta": delta, "win": win,
                    }
                    with open(LOG_PATH, "a") as f:
                        f.write(json.dumps({
                            "seed_idx": seed_idx, "batch": "AllRandom",
                            "game": game_name, "n": n,
                            "seed": seed, "turns": turns_played,
                            "scores": scores,
                            "focal_score": focal, "opp_mean_score": opp_mean,
                            "focal_z": z, "delta": delta, "win": win,
                        }) + "\n")
                except Exception as e:
                    with open(LOG_PATH, "a") as f:
                        f.write(json.dumps({
                            "seed_idx": seed_idx, "batch": "AllRandom",
                            "game": game_name, "n": n, "seed": seed,
                            "error": str(e),
                        }) + "\n")
                    results[(seed_idx, game_name, n)] = None
                silent_buf.truncate(0); silent_buf.seek(0)

    print(f"Done in {time.time()-start:.1f}s. Games: {len(results)}")

    def _cell(gm, n, field):
        return [results[(s, gm, n)][field] for s in range(NUM_SEEDS)
                if results.get((s, gm, n)) is not None]

    def mean_of(lst):
        return sum(lst) / len(lst) if lst else float("nan")

    def se_of(lst):
        if len(lst) < 2: return float("nan")
        m = mean_of(lst)
        var = sum((x - m) ** 2 for x in lst) / (len(lst) - 1)
        return math.sqrt(var / len(lst))

    header = f"{'Game':<20}" + "".join(f"{'n='+str(n):>10}" for n in t.SIZES) + f"{'avg':>10}"

    def render(title, agg_fn, fmt="+10.3f"):
        print(f"\n=== {title} ===")
        print(header)
        for gm in t.GAMES:
            row_vals = [agg_fn(gm, n) for n in t.SIZES]
            valid = [v for v in row_vals if not (isinstance(v, float) and math.isnan(v))]
            avg = sum(valid) / len(valid) if valid else float("nan")
            row = f"{gm:<20}" + "".join(f"{v:{fmt}}" for v in row_vals) + \
                  f"{avg:{fmt}}"
            print(row)

    render("Mean focal-seat raw score (uniform-random players)",
           lambda g, n: mean_of(_cell(g, n, "focal")), "+10.2f")
    render("Mean opp raw score",
           lambda g, n: mean_of(_cell(g, n, "opp_mean")), "+10.2f")
    render("Mean focal z-score (within game)",
           lambda g, n: mean_of(_cell(g, n, "z")))
    render("SE of focal z (across 10 seeds)",
           lambda g, n: se_of(_cell(g, n, "z")))
    render("Focal win rate % (out of 10 seeds)",
           lambda g, n: 100.0 * mean_of(_cell(g, n, "win")), "+10.1f")

    print(f"\nLog: {LOG_PATH}")


if __name__ == "__main__":
    main()
