"""Adapted from analysis/rebuild_aligned/scripts/logistic_identity_test.py: the pairs come from datasets/data/pairwise_advantage.csv + the attribute files via logistic_data.load_pairs(); outputs go to datasets/data/logistic/.
Do the six attributes capture the advantage between agents, or is there residual agent-specific advantage?
Pairwise win models (within-match pairs + cross-match pairs that differ by one player; both directions, ties dropped):
  M1  global:           logit P(a beats b) = beta . (x_a - x_b)                                   (6 params)
  M2  per-game:         beta_game . (x_a - x_b)                                                    (30)
  M3  per-game + id:    beta_game . (x_a - x_b) + s_agent(a) - s_agent(b)                          (30 + 7)
  M4  per-game + id x game (supplementary):  ... + s_{agent,game}(a) - s_{agent,game}(b)          (30 + 35)
No intercept (pairs are symmetric). Unpenalised maximum likelihood.
Quality: out-of-sample AUC and mean log-probability (log-lik per pair). Repeated 5-fold CV with folds assigned to MATCHES (Id): a pair is a test pair only when both its
matches are in the held-out fold, and a training pair only when neither is (no match appears on both sides). 10 repeats; every pair's prediction is averaged over the repeats in which
it was a test pair. Uncertainty: cluster bootstrap over matches (id_a) of the pooled out-of-sample predictions, paired across models.
Run from project root: python datasets/scripts/logistic_identity_test.py
"""
import os, sys, warnings, time
import numpy as np, pandas as pd
sys.path.insert(0, "datasets/scripts")
from logistic_data import load_pairs
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
OUT = "datasets/data/logistic"
R0 = load_pairs()
AGENTS = sorted(set(R0.a)); GAMES = sorted(R0.Game.unique()); AI = {a: i for i, a in enumerate(AGENTS)}; GI = {g: i for i, g in enumerate(GAMES)}
K_FOLDS, REPS, BOOT = 5, 10, 500


def build_pairs():
    R = R0
    return pd.DataFrame({"g": R.Game.map(GI).values, "ida": R.id_a.values, "idb": R.id_b.values, "a": R.a.map(AI).values, "b": R.b.map(AI).values, "x": list(R["diff"].values), "y": R.y.values})


def design(P):
    X = np.vstack(P.x.values); n = len(P); g = P.g.values; a = P.a.values; b = P.b.values
    F1 = X
    F2 = np.zeros((n, 6 * len(GAMES)))
    for k in range(len(GAMES)): F2[g == k, 6 * k:6 * k + 6] = X[g == k]
    I = np.zeros((n, len(AGENTS))); I[np.arange(n), a] += 1; I[np.arange(n), b] -= 1; I = I[:, 1:]          # reference agent dropped
    F3 = np.hstack([F2, I])
    IG = np.zeros((n, len(GAMES) * (len(AGENTS) - 1)))
    for k in range(len(GAMES)):
        s = g == k; ii = np.where(s)[0]
        for ag, sgn in ((a, 1), (b, -1)):
            m = ag[s] > 0; IG[ii[m], k * (len(AGENTS) - 1) + ag[s][m] - 1] += sgn
    F4 = np.hstack([F2, IG])
    # baselines (no per-game attributes). A game main effect cancels in a pairwise difference (both players are in the same game), so "agent + game identity" = agent x game strengths.
    return {"M1 global": F1, "M2 per-game": F2, "M3 per-game + id": F3, "M4 per-game + id x game": F4,
            "B1 agent only": I, "B2 agent x game only": IG, "B3 global attrs + id": np.hstack([F1, I])}


def fit_pred(Ftr, ytr, Fte):
    m = LogisticRegression(penalty=None, solver="lbfgs", max_iter=5000, fit_intercept=False).fit(Ftr, ytr); return m.predict_proba(Fte)[:, 1]


def cv(P, F, seed=0, models=None):
    """pooled out-of-sample prediction per pair (mean over repeats), for each model"""
    rng = np.random.default_rng(seed); ids = np.unique(np.concatenate([P.ida.values, P.idb.values])); y = P.y.values
    models = models or list(F); S = {m: np.zeros(len(P)) for m in models}; N = np.zeros(len(P))
    for r in range(REPS):
        fold = dict(zip(ids, rng.integers(0, K_FOLDS, len(ids)))); fa = P.ida.map(fold).values; fb = P.idb.map(fold).values
        for k in range(K_FOLDS):
            te = (fa == k) & (fb == k); tr = (fa != k) & (fb != k)
            if te.sum() == 0: continue
            for m in models: S[m][te] += fit_pred(F[m][tr], y[tr], F[m][te])
            N[te] += 1
    ok = N > 0
    return {m: S[m][ok] / N[ok] for m in models}, ok


def metrics(y, p):
    p = np.clip(p, 1e-9, 1 - 1e-9); return roc_auc_score(y, p), np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)), np.mean((p > .5) == y)


def evaluate(P, F, tag, rng_seed=1, models=None, boot=True):
    pred, ok = cv(P, F, models=models); y = P.y.values[ok]; cl = P.ida.values[ok]; models = list(pred); res = []
    for m in models: a, l, acc = metrics(y, pred[m]); res.append(dict(scenario=tag, model=m, AUC=a, logprob=l, acc=acc, n_pairs=int(ok.sum())))
    R = pd.DataFrame(res)
    if boot:
        rng = np.random.default_rng(rng_seed); uc = np.unique(cl); idx = {u: np.where(cl == u)[0] for u in uc}
        base = models[0]; B = {m: [] for m in models}; Bl = {m: [] for m in models}
        for _ in range(BOOT):
            s = np.concatenate([idx[u] for u in rng.choice(uc, len(uc))])
            for m in models: a, l, _ = metrics(y[s], pred[m][s]); B[m].append(a); Bl[m].append(l)
        for m in models: R.loc[R.model == m, ["AUC_sd", "logprob_sd"]] = [np.std(B[m]), np.std(Bl[m])]
        # paired differences relative to every other model are returned for the comparison of interest
        diffs = {}
        for m1, m0 in [("M2 per-game", "M1 global"), ("M3 per-game + id", "M2 per-game"), ("M4 per-game + id x game", "M2 per-game")]:
            if m1 in B and m0 in B:
                da = np.array(B[m1]) - np.array(B[m0]); dl = np.array(Bl[m1]) - np.array(Bl[m0])
                diffs[(m1, m0)] = (np.mean(da), np.percentile(da, 2.5), np.percentile(da, 97.5), np.mean(dl), np.percentile(dl, 2.5), np.percentile(dl, 97.5))
        return R, diffs
    return R, {}


def lrt(P, F):
    """in-sample likelihood-ratio test M3 vs M2 (chi2 with 7 df)"""
    from scipy.stats import chi2
    y = P.y.values; ll = {}
    for m in ["M2 per-game", "M3 per-game + id"]:
        mod = LogisticRegression(penalty=None, solver="lbfgs", max_iter=5000, fit_intercept=False).fit(F[m], y); p = np.clip(mod.predict_proba(F[m])[:, 1], 1e-12, 1 - 1e-12); ll[m] = np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
    st = 2 * (ll["M3 per-game + id"] - ll["M2 per-game"]); return st, chi2.sf(st, len(AGENTS) - 1)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); P = build_pairs(); F = design(P); print(f"pairs {len(P)} (cross {int((P.ida != P.idb).sum())}); build {time.time()-t0:.0f}s", flush=True)
    R, dd = evaluate(P, F, "observed"); diffs = []
    print(R.round(4).to_string(), flush=True)
    for k, v in dd.items():
        print("diff", k, np.round(v, 4)); diffs.append(dict(scenario="observed", comparison=f"{k[0]} - {k[1]}", dAUC=v[0], dAUC_lo=v[1], dAUC_hi=v[2], dlogprob=v[3], dlogprob_lo=v[4], dlogprob_hi=v[5]))
    st, p = lrt(P, F); print(f"in-sample LRT M3 vs M2: chi2(7)={st:.1f}, p={p:.3g}")
    diffs.append(dict(scenario="observed", comparison="LRT M3 vs M2 (in-sample)", dAUC=st, dlogprob=p))
    R.to_csv(f"{OUT}/logistic_identity_test_metrics.csv", index=False); pd.DataFrame(diffs).to_csv(f"{OUT}/logistic_identity_test_diffs.csv", index=False); print(f"done {time.time()-t0:.0f}s")
