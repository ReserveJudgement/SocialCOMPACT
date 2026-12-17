"""One-file summaries of the pairwise logistic win models (datasets/data/logistic/ holds the raw outputs of the three scripts).

  logistic_cv_results.csv    5-fold cross-validation (folds assigned to matches, 10 repeats; a pair is a test pair only when both its matches are held out)
        rows: model (M1 global, M2 per-game, M3 per-game + id, M4 per-game + id x game, baselines B1-B3), out-of-fold AUC, mean log-probability, accuracy, bootstrap SDs (cluster
        bootstrap over matches), number of test pairs;  then the paired differences between models (95% CI) and the in-sample likelihood-ratio test M3 vs M2 (columns LRT_*)
  logistic_coefficients.csv  multivariate coefficients (log-odds of winning per SD of the attribute difference) of the pooled model (GLOBAL) and of each game type:
        coefficient, bootstrap SE and 95% CI (match-cluster bootstrap, B=1000 replicates saved in logistic_coef_tests_boots.npz), univariate coefficient and univariate AUC
Run from the project root (after the three logistic scripts):  python datasets/scripts/summarize_logistic.py
"""
import numpy as np, pandas as pd

L = "datasets/data/logistic/"; OUT = "datasets/data/"
m = pd.read_csv(L + "logistic_identity_test_metrics.csv"); m = m[m.scenario == "observed"].drop(columns="scenario")
m.insert(0, "row_type", "model")
d = pd.read_csv(L + "logistic_identity_test_diffs.csv"); d = d[d.scenario == "observed"].drop(columns="scenario")
lrt = d.comparison.str.startswith("LRT")
dd = d[~lrt].rename(columns={"comparison": "model", "dAUC": "AUC", "dAUC_lo": "AUC_lo", "dAUC_hi": "AUC_hi", "dlogprob": "logprob", "dlogprob_lo": "logprob_lo", "dlogprob_hi": "logprob_hi"})
dd.insert(0, "row_type", "paired_difference")
lr = d[lrt].rename(columns={"comparison": "model", "dAUC": "LRT_chi2", "dlogprob": "LRT_p"})[["model", "LRT_chi2", "LRT_p"]]
lr["LRT_df"] = 7; lr["model"] = "M3 per-game + id vs M2 per-game (in-sample likelihood-ratio test)"; lr.insert(0, "row_type", "likelihood_ratio_test")
pd.concat([m, dd, lr], ignore_index=True).to_csv(OUT + "logistic_cv_results.csv", index=False)

C = pd.read_csv(L + "logistic_rank_check_coefs.csv"); bt = np.load(L + "logistic_coef_tests_boots.npz")
CO = ["Influence", "Assertiveness", "Amenability", "Learning", "Prediction", "Predictability"]   # order of the columns in the saved bootstrap replicates
rows = []
for r in C.itertuples(index=False):
    b = bt[r.setting][:, CO.index(r.predictor)]
    rows.append(dict(setting=r.setting, attribute="Transparency" if r.predictor == "Predictability" else r.predictor, coefficient=r.M_coef, boot_se=b.std(ddof=1),
                     ci_lo=np.percentile(b, 2.5), ci_hi=np.percentile(b, 97.5), univariate_coefficient=r.U_coef, univariate_auc=r.AUC))
pd.DataFrame(rows).to_csv(OUT + "logistic_coefficients.csv", index=False)
print(pd.read_csv(OUT + "logistic_cv_results.csv")[["row_type", "model", "AUC", "AUC_sd"]].round(4).to_string(index=False))
print(pd.read_csv(OUT + "logistic_coefficients.csv").query("setting == 'GLOBAL'").round(3).to_string(index=False))
