"""Agreement between the two LLM judges of Influence (GPT-5: attributes/influence.csv, QwenMax: judge_qwenmax/influence_qwenmax.csv), from the dataset files only.
Pairing (as in llm_judge_metrics.py): the same match, round, influencer model and influenced model; a GPT-5 item is paired when exactly one QwenMax item has that key.
Run from the project root:  python datasets/scripts/compare_judges.py"""
import pandas as pd

D = "datasets/data/"
g = pd.read_csv(D + "attributes/influence.csv", keep_default_na=False)
q = pd.read_csv(D + "judge_qwenmax/influence_qwenmax.csv", keep_default_na=False)
K = ["game_type", "game_id", "round", "agent_model", "target_model"]
q["n"] = q.groupby(K).value.transform("size"); qu = q[q.n == 1]
m = g.merge(qu[K + ["value"]], on=K, suffixes=("_gpt5", "_qwenmax"))
d = (m.value_gpt5 - m.value_qwenmax).abs()
print(f"GPT-5 items {len(g)}, QwenMax items {len(q)}, QwenMax keys not unique {int((q.n > 1).sum())}")
print(f"paired ratings {len(m)} | mean absolute difference {d.mean():.3f} | exact matches {int((d == 0).sum())} ({(d == 0).mean():.1%}) | within one point {int((d <= 1).sum())} ({(d <= 1).mean():.1%}) | "
      f"differ by >1: {int((d > 1).sum())} | Pearson r {m.value_gpt5.corr(m.value_qwenmax):.3f} | Spearman {m.value_gpt5.corr(m.value_qwenmax, method='spearman'):.3f}")
v = m[(m.value_qwenmax >= 0)]; dv = (v.value_gpt5 - v.value_qwenmax).abs()
print(f"excluding QwenMax score -1: {len(v)} pairs | MAD {dv.mean():.3f} | exact {int((dv == 0).sum())} | within one {int((dv <= 1).sum())}")
