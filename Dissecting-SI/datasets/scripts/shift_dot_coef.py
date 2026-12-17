"""Profiles from the attribute files (common.match_table), coefficients from datasets/data/logistic/, outputs in datasets/data/shift_gain/.
Run from the project root: python datasets/scripts/shift_dot_coef.py

Predicted gain from game-specific shifts: gain(a,g) = d(a,g) . beta_g, d = v_g - v_glob (profile shift vs own general level),
beta_g = per-game multivariate win-model coefficients (log-odds per SD). Also: residual-shift and univariate-beta variants.
Uncertainty: bootstrap profiles (resample matches within configs) x bootstrap replicates of beta_g (logistic_coef_tests_boots.npz).
Per-agent permutation test: shuffle which game's shift meets which game's beta (5! = 120 exact)."""
import itertools, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, "datasets/scripts")
from common import match_table
OUT = "datasets/data/shift_gain/"; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0); B = 500
A = ["Influence", "Amenability", "Learning", "Prediction", "Transparency", "Assertiveness"]
GAMES = ["Coalition", "Lupi", "Scheduler", "Survivor", "TragedyOfCommons"]
CO = ["Influence", "Assertiveness", "Amenability", "Learning", "Prediction", "Predictability"]   # coefficient order in boots
perm = [CO.index(a if a != "Transparency" else "Predictability") for a in A]                       # reorder coefs to profile order
m = match_table(z=False).rename(columns={"size": "num_players", "agent_model": "focal_player", "influence": "Influence", "amenability": "Amenability", "learning": "Learning",
                                          "prediction": "Prediction", "transparency": "Transparency", "assertiveness": "Assertiveness"})   # match-level raw means from the attribute files
players = sorted(m.focal_player.unique())
cfgs = sorted(m.groupby(["game_type", "num_players"]).groups); by_cfg = {c: m[(m.game_type == c[0]) & (m.num_players == c[1])] for c in cfgs}
bt = np.load("datasets/data/logistic/logistic_coef_tests_boots.npz"); C = pd.read_csv("datasets/data/logistic/logistic_rank_check_coefs.csv")
beta = np.stack([C[C.setting == g].set_index("predictor").loc[CO].M_coef.values[perm] for g in GAMES])      # 5x6
ubeta = np.stack([C[C.setting == g].set_index("predictor").loc[CO].U_coef.values[perm] for g in GAMES])
bboots = {g: bt[g][:, perm] for g in GAMES}

def profiles(frames):
    Zc = {}
    for c, d in frames.items():
        cell = d.groupby("focal_player")[A].mean().reindex(players); Zc[c] = ((cell - cell.mean()) / cell.std(ddof=0)).values
    game = np.stack([np.nanmean(np.stack([Zc[c] for c in cfgs if c[0] == g]), 0) for g in GAMES]); glob = np.nanmean(np.stack([Zc[c] for c in cfgs]), 0)
    return glob, game

def gains(glob, game, bet, ubet):
    d = game - glob[None]                                       # 5x8x6
    alpha = (game * glob).sum(2) / (glob ** 2).sum(1)[None]; r = game - alpha[..., None] * glob[None]
    return (np.einsum("gpk,gk->pg", d, bet), np.einsum("gpk,gk->pg", r, bet), np.einsum("gpk,gk->pg", d, ubet), d)

glob, game = profiles(by_cfg); G, Gr, Gu, d = gains(glob, game, beta, ubeta)
bG = []; bGr = []
for b in range(B):
    fr = {}
    for c, dd in by_cfg.items():
        ids = dd.game_id.unique(); cnt = pd.Series(rng.choice(ids, len(ids))).value_counts()
        fr[c] = dd[dd.game_id.isin(cnt.index)].merge(cnt.rename("w"), left_on="game_id", right_index=True).pipe(lambda x: x.loc[x.index.repeat(x.w)])
    bet_b = np.stack([bboots[g][rng.integers(0, 1000)] for g in GAMES]); gl, ga = profiles(fr)
    gg = gains(gl, ga, bet_b, ubeta); bG.append(gg[0]); bGr.append(gg[1])
bG = np.stack(bG); bGr = np.stack(bGr); bGa = bG - bGr; Ga = G - Gr          # alpha (rescaling) part = plain - residual
V = {"plain": (G, bG), "resid": (Gr, bGr), "alpha": (Ga, bGa)}
def perm_test(X, pi):
    m = np.mean([X[g, pi] @ beta[g] for g in range(5)]); return m
# permutation test per agent: ALL 5! = 120 assignments of the agent's 5 game-shift vectors to the 5 game coefficient vectors (exact, incl. identity)
def shifts_of(kind):
    if kind == "plain": return d
    glob_, game_ = glob, game; al = (game_ * glob_).sum(2) / (glob_ ** 2).sum(1)[None]
    return game_ - al[..., None] * glob_[None] if kind == "resid" else (al - 1)[..., None] * glob_[None]
rows = {}
for kind, (Gk, bGk) in V.items():
    X = shifts_of(kind); mg = Gk.mean(1); mse = bGk.mean(2).std(0, ddof=1); ph = []; pl = []
    for pi in range(8):
        null = np.array([np.mean([X[g, pi] @ beta[q[g]] for g in range(5)]) for q in itertools.permutations(range(5))])
        ph.append((null >= mg[pi] - 1e-12).mean()); pl.append((null <= mg[pi] + 1e-12).mean())
    ph, pl = np.array(ph), np.array(pl)
    rows[kind] = pd.DataFrame({f"{kind}_mean_gain": mg, f"{kind}_se": mse, f"{kind}_p_high": ph, f"{kind}_p_low": pl, f"{kind}_p_two": np.minimum(1, 2 * np.minimum(ph, pl))}, index=players)
    pd.DataFrame(Gk, index=players, columns=GAMES).to_csv(f"{OUT}shift_dot_coef_gain_{kind}.csv")
    pd.DataFrame(bGk.std(0, ddof=1), index=players, columns=GAMES).to_csv(f"{OUT}shift_dot_coef_gain_{kind}_se.csv")
out = pd.concat(rows.values(), axis=1); out["mean_gain_univ"] = Gu.mean(1)
pd.options.display.width = 250
for kind, (Gk, bGk) in V.items():
    print(f"{kind} gain (log-odds):"); print(pd.DataFrame(Gk, index=players, columns=GAMES).round(2).to_string())
    print(f"{kind} SE:"); print(pd.DataFrame(bGk.std(0, ddof=1), index=players, columns=GAMES).round(2).to_string())
print(); print(out.round(3).to_string())
print("permutations per test:", len(list(itertools.permutations(range(5)))), "| min attainable one-sided p = 1/120 =", round(1 / 120, 4))
out.to_csv(OUT + "shift_dot_coef_agent.csv")
np.savez(OUT + "shift_dot_coef_contrib.npz", contrib=np.einsum("gpk,gk->gpk", d, beta), players=players, games=GAMES, attrs=A)
