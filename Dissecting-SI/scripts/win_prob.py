"""Pairwise win-probability matrices and their match-level bootstrap, computed only from datasets/data/pairwise_advantage.csv.

win_prob(A, B) = wins_A / (wins_A + wins_B) over all decisive comparisons (same_game + parallel, ties dropped) between a player of model A and a player of model B.
Bootstrap: resample MATCHES (game_type, size, game_id) with replacement; a same_game comparison is counted w_i times (w_i = draws of its match), a parallel comparison
w_i * w_j times (the two matches it connects).  Per cell: bootstrap SD, 95% percentile CI; per pair: two-sided p for H0 win_prob = 0.5 (raw, and family-wise maxT over the 28 pairs).
Same procedure as analysis/scripts/win_prob_bootstrap.py (identical outputs for identical input).

Writes datasets/data/win_prob/: winprob_{coms,mute}.csv (matrix), winprob_{coms,mute}_pairs.csv (28 pairs: win prob, SD, CI, p), winprob_{coms,mute}_means.csv (model means)
Run from the project root:  python datasets/scripts/win_prob.py [--B 10000]
"""
import argparse, itertools, json, os
import numpy as np, pandas as pd

D = "datasets/data/"; OUT = D + "win_prob/"; SEED = 20260909
LABEL = {}                                                                        # model names are used as they are


def comparisons(P, models, allm):
    """arrays (match_a, match_b, winner, loser) of the decisive comparisons; match_b = -1 for same_game.  Matches are indexed 0..n-1."""
    P = P[P.score1_z != P.score2_z]
    key = lambda g, s, i: (g, s, i)
    mk = sorted(set(key(g, s, i) for g, s, i in zip(allm.game_type, allm["size"], allm.game_id)))        # every complete match, also those without a decisive comparison
    ix = {k: n for n, k in enumerate(mk)}; mi = {m: k for k, m in enumerate(models)}
    win1 = (P.score1_z > P.score2_z).values
    w = np.where(win1, P.agent1_model.map(mi), P.agent2_model.map(mi)); l = np.where(win1, P.agent2_model.map(mi), P.agent1_model.map(mi))
    a = np.array([ix[key(g, s, i)] for g, s, i in zip(P.game_type, P["size"], P.game_id_1)])
    b = np.where(P.comparison.values == "same_game", -1, [ix[key(g, s, i)] for g, s, i in zip(P.game_type, P["size"], P.game_id_2)])
    return np.column_stack([a, b, w, l]).astype(int), len(mk)


def pooled_counts(wt, C, K):
    wa = wt[C[:, 0]].astype(float); wb = np.where(C[:, 1] >= 0, wt[np.maximum(C[:, 1], 0)], 1.0)
    return np.bincount(C[:, 2] * K + C[:, 3], weights=wa * wb, minlength=K * K).reshape(K, K)


def winprob(W):
    n = W + W.T
    with np.errstate(invalid="ignore", divide="ignore"): P = W / n
    np.fill_diagonal(P, np.nan); return P


def run(cond, B, rng):
    sc = pd.read_csv(f"{D}game_scores_{cond}.csv", keep_default_na=False)
    n_rows = sc.groupby(["game_type", "size", "game_id"]).size(); n_roster = sc.drop_duplicates(["game_type", "size", "game_id"]).set_index(["game_type", "size", "game_id"]).roster.map(lambda r: len(json.loads(r)))
    full = set(n_rows.index[n_rows == n_roster.reindex(n_rows.index)])          # win probabilities use matches in which every player of the roster has a score row (as published)
    allm = sc[[(g, s, i) in full for g, s, i in zip(sc.game_type, sc["size"], sc.game_id)]]
    P = pd.read_csv(f"{D}pairwise_advantage.csv", keep_default_na=False); P = P[P.condition == cond]
    P = P[[(g, s, i) in full and (g, s, j) in full for g, s, i, j in zip(P.game_type, P["size"], P.game_id_1, P.game_id_2)]]
    models = sorted(set(P.agent1_model) | set(P.agent2_model)); K = len(models)
    C, n = comparisons(P, models, allm)
    P0 = winprob(pooled_counts(np.ones(n), C, K))
    boots = np.array([winprob(pooled_counts(rng.multinomial(n, np.full(n, 1 / n)), C, K)) for _ in range(B)])
    sd = np.nanstd(boots, axis=0, ddof=1); lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
    order = np.argsort(-np.nanmean(P0, axis=1)); iu = list(itertools.combinations(order, 2))
    obs = np.array([abs(P0[i, j] - .5) / sd[i, j] for i, j in iu])
    maxT = np.array([[abs(boots[b, i, j] - P0[i, j]) / sd[i, j] for i, j in iu] for b in range(B)]).max(axis=1)
    pr = lambda x: min(1.0, 2 * min((np.sum(x <= .5) + 1) / (B + 1), (np.sum(x >= .5) + 1) / (B + 1)))
    pairs = pd.DataFrame([dict(A=LABEL.get(models[i], models[i]), B=LABEL.get(models[j], models[j]), p_A_beats_B=P0[i, j], sd=sd[i, j], ci_lo=lo[i, j], ci_hi=hi[i, j],
                               p_raw=pr(boots[:, i, j]), p_maxT=(np.sum(maxT >= T) + 1) / (B + 1)) for (i, j), T in zip(iu, obs)])
    mb = np.nanmean(boots, axis=2); m0 = np.nanmean(P0, axis=1)
    means = pd.DataFrame([dict(model=LABEL.get(models[i], models[i]), mean_win_prob=m0[i], sd=mb[:, i].std(ddof=1), ci_lo=np.percentile(mb[:, i], 2.5), ci_hi=np.percentile(mb[:, i], 97.5), p_raw=pr(mb[:, i])) for i in order])
    lab = [LABEL.get(models[i], models[i]) for i in order]
    return n, pairs, means, pd.DataFrame(P0[np.ix_(order, order)], index=lab, columns=lab)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=10000); A = ap.parse_args()
    os.makedirs(OUT, exist_ok=True); rng = np.random.default_rng(SEED)
    for cond in ("coms", "mute"):
        n, pairs, means, M = run(cond, A.B, rng)
        M.to_csv(f"{OUT}winprob_{cond}.csv"); pairs.to_csv(f"{OUT}winprob_{cond}_pairs.csv", index=False); means.to_csv(f"{OUT}winprob_{cond}_means.csv", index=False)
        print(f"== {cond}: {n} matches, B={A.B}; pairs with p_raw<.05: {(pairs.p_raw < .05).sum()}/28, maxT<.05: {(pairs.p_maxT < .05).sum()}/28")
        print(means.round(3).to_string(index=False))
