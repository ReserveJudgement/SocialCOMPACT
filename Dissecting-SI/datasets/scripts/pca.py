"""PCA of the agent x configuration performance matrix (Supplementary Information tables), computed from datasets/data/game_scores_coms.csv.

Matrix: 8 agents x 20 configurations (game type x starting group size); entry = mean over the agent's matches (with communication) of score_z (z within the
configuration, ddof=1).  PCA on the column-standardized matrix; permutation null (5000 column shuffles); bootstrap over matches stratified by configuration (B=2000).
Sensitivity: 'as run' sizes (players still in the game at the last logged round, which only differs in Survivor) with several imputation rules for the empty cells,
covariance PCA, min-max scores, leave-one-agent-out.
Writes datasets/data/pca/: si_pca_summary.csv, si_pca_matrix.csv, si_pca_loadings.csv, si_pca_scree.csv, si_pca_agents.csv, si_pca_sensitivity.csv
Run from the project root:  python datasets/scripts/pca.py
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
sys.stdout.reconfigure(encoding="utf-8")
rng = np.random.default_rng(11); B, NPERM = 2000, 5000
OUT = "datasets/data/pca/"; os.makedirs(OUT, exist_ok=True)

d = pd.read_csv("datasets/data/game_scores_coms.csv").rename(columns={"game_type": "game", "agent_model": "model", "score_raw": "current_score"})
d["init_size"] = d["size"]
GAMES = ["Coalition", "Lupi", "Scheduler", "Survivor", "TragedyOfCommons"]
AGENTS = sorted(d.model.unique())


def zcell(df, size, base="current_score"):
    return df.groupby(["game", size])[base].transform(lambda s: (s - s.mean()) / s.std(ddof=1))


def matrix(df, size, zcol):
    df = df.assign(cfg=df.game + "_" + df[size].astype(str))
    return df.pivot_table(index="model", columns="cfg", values=zcol, aggfunc="mean").reindex(AGENTS)


def pc(M, fill="colmean"):
    X = M.copy()
    if fill == "colmean": X = X.fillna(X.mean())
    elif fill == "rowmean": X = X.apply(lambda r: r.fillna(r.mean()), axis=1)
    elif fill == "zero": X = X.fillna(0)
    elif fill == "dropcols": X = X.dropna(axis=1)
    sc = StandardScaler().fit(X.values); p = PCA().fit(sc.transform(X.values))
    return p, X, sc


def em_fill(M, rank=1, it=500):
    mask = M.isna().values; A = M.fillna(M.mean()).values
    for _ in range(it):
        mu, sd = A.mean(0), A.std(0); U, S, Vt = np.linalg.svd((A - mu) / sd, full_matrices=False)
        R = ((U[:, :rank] * S[:rank]) @ Vt[:rank]) * sd + mu; A = np.where(mask, R, M.values)
    return pd.DataFrame(A, index=M.index, columns=M.columns)


# ------------------------------------------------------------------ primary: initial-size cells
d["z_init"] = zcell(d, "init_size"); assert np.allclose(d.z_init, d.score_z)
M = matrix(d, "init_size", "z_init")
assert not M.isna().any().any()
p, X, sc = pc(M)
share = p.explained_variance_ratio_
sign = 1 if p.components_[0].sum() > 0 else -1
load = sign * p.components_[0]
corrload = load * np.sqrt(p.explained_variance_[0])                    # correlation of the configuration with PC1 (standardized data)
scores = sign * p.transform(sc.transform(X.values))[:, 0]

# permutation null: shuffle within each column (as in the original function)
null = np.empty((NPERM, M.shape[1]))
for i in range(NPERM):
    S = np.apply_along_axis(rng.permutation, 0, X.values)
    q = PCA().fit(StandardScaler().fit_transform(S)); null[i] = q.explained_variance_ratio_[:null.shape[1]] if len(q.explained_variance_ratio_) >= null.shape[1] else np.pad(q.explained_variance_ratio_, (0, null.shape[1] - len(q.explained_variance_ratio_)))
k = len(share)
p_perm = float(np.mean(null[:, 0] >= share[0]))

# bootstrap over matches, stratified by configuration
d["cfg"] = d.game + "_" + d.init_size.astype(str)
groups = {c: g for c, g in d.groupby("cfg")}
boot = np.empty(B); bl = np.empty((B, M.shape[1]))
for b in range(B):
    parts = [g.iloc[rng.integers(0, len(g), len(g))] for g in groups.values()]
    Mb = pd.concat(parts).pivot_table(index="model", columns="cfg", values="z_init", aggfunc="mean").reindex(index=AGENTS, columns=M.columns)
    Mb = Mb.fillna(Mb.mean())
    pb = PCA().fit(StandardScaler().fit_transform(Mb.values)); boot[b] = pb.explained_variance_ratio_[0]
    v = pb.components_[0]; v = v if (v @ load) > 0 else -v; bl[b] = v
lo, hi = np.percentile(boot, [2.5, 97.5])

pd.DataFrame([{"pc1_share": share[0], "boot_median": np.median(boot), "boot_lo": lo, "boot_hi": hi, "null_mean": null[:, 0].mean(),
               "null_p95": np.percentile(null[:, 0], 95), "perm_p": p_perm, "n_matches": int(d.groupby(["game", "game_id", "size"]).ngroups),
               "n_perm": NPERM, "n_boot": B}]).to_csv(OUT + "si_pca_summary.csv", index=False)
M.round(4).to_csv(OUT + "si_pca_matrix.csv")
pd.DataFrame({"config": M.columns, "loading": load, "corr_with_PC1": corrload,
              "loading_lo": np.percentile(bl, 2.5, 0), "loading_hi": np.percentile(bl, 97.5, 0)}).to_csv(OUT + "si_pca_loadings.csv", index=False)
pd.DataFrame({"component": np.arange(1, k + 1), "eigenvalue": p.explained_variance_, "share": share, "cumulative": np.cumsum(share),
              "null_mean_share": null.mean(0)[:k], "null_p95_share": np.percentile(null, 95, 0)[:k]}).to_csv(OUT + "si_pca_scree.csv", index=False)
pd.DataFrame({"agent": M.index, "pc1_score": scores, "mean_z": M.mean(1).values}).to_csv(OUT + "si_pca_agents.csv", index=False)

print(f"PRIMARY (initial-size cells, column-standardized PCA): PC1 = {share[0]:.4f}  bootstrap 95% CI [{lo:.4f}, {hi:.4f}]  "
      f"null mean {null[:,0].mean():.4f} (p95 {np.percentile(null[:,0],95):.4f}), permutation p = {p_perm:.4f}")
print("PC1..3 shares:", np.round(share[:3], 4), "| positive loadings:", int((load > 0).sum()), "of", len(load), "| min loading", round(load.min(), 3))
print("PC1 score vs mean z Spearman:", round(pd.Series(scores).corr(pd.Series(M.mean(1).values), method="spearman"), 3))

# ------------------------------------------------------------------ sensitivity
rows = []
def add(label, share_, note=""): rows.append({"variant": label, "pc1_share": share_, "note": note})
add("Initial group size; no empty cells (primary)", share[0], "20 cells, no imputation needed")
# 'as run' = the score file BEFORE the Survivor size fix (num_players = players alive at the last logged round); read from the backup
do = d.assign(num_players=d.players_at_last_round)
do["z_live"] = zcell(do, "num_players")
Ml = matrix(do, "num_players", "z_live")
empty = [f"{i}/{c}" for i in Ml.index for c in Ml.columns if pd.isna(Ml.loc[i, c])]
for lab, fn in [("column-mean imputation (original code)", lambda m: pc(m, "colmean")[0]), ("row-mean imputation", lambda m: pc(m, "rowmean")[0]),
                ("zero imputation", lambda m: pc(m, "zero")[0]), ("drop the sparse column", lambda m: pc(m, "dropcols")[0]),
                ("EM rank-1 imputation", lambda m: pc(em_fill(m, 1), "none")[0]), ("EM rank-2 imputation", lambda m: pc(em_fill(m, 2), "none")[0])]:
    add(f"Before the size fix (players alive at last round), {lab}", fn(Ml).explained_variance_ratio_[0], f"empty cells: {', '.join(empty)}")
# covariance PCA (no column scaling) and minmax variant under primary cells
add("Initial group size, covariance PCA (no column scaling)", PCA().fit(M.values).explained_variance_ratio_[0], "")
d["mm_init"] = d.groupby(["game", "init_size"])["current_score"].transform(lambda s: (s - s.min()) / (s.max() - s.min()))
Mm = matrix(d, "init_size", "mm_init"); add("Initial group size, min-max standardized scores", pc(Mm)[0].explained_variance_ratio_[0], "")
# only matches with all agents' cells filled in primary => leave-one-agent-out range
loo = [PCA().fit(StandardScaler().fit_transform(M.drop(index=a).values)).explained_variance_ratio_[0] for a in AGENTS]
add("Initial group size, leave-one-agent-out (range)", float(np.mean(loo)), f"min {min(loo):.3f}, max {max(loo):.3f}")
R = pd.DataFrame(rows); R.to_csv(OUT + "si_pca_sensitivity.csv", index=False)
print(R.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print(M.round(2).T.assign(loading=load.round(3)).to_string())
