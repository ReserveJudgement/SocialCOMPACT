"""Shared loaders and aggregations for the dataset scripts (read only datasets/data/).  Run scripts from the project root.

Attribute names (file stem -> column in UnitedMetrics):  influence -> Influence_Score, assertiveness -> Assertiveness_Score, amenability -> Amenability_Score,
learning -> Learning_Score, prediction -> Prediction_Score, transparency -> Predictability_Score
"""
import json
import pandas as pd

D = "datasets/data/"
ATTRS = ["influence", "assertiveness", "amenability", "learning", "prediction", "transparency"]          # order of the logistic models
PAPER = ["Prediction", "Transparency", "Influence", "Amenability", "Learning", "Assertiveness"]           # order of the dot plot / zscores_by_config
UM = {"influence": "Influence_Score", "assertiveness": "Assertiveness_Score", "amenability": "Amenability_Score", "learning": "Learning_Score",
      "prediction": "Prediction_Score", "transparency": "Predictability_Score"}
MATCH = ["game_type", "size", "game_id"]


def load_items(attr):
    return pd.read_csv(f"{D}attributes/{attr}.csv", keep_default_na=False, na_values=[""], dtype={"agent_name": str, "target_name": str})


def match_level(attr, z=False):
    """Mean attribute value of each agent model in each match.
    z=False: raw (mean over rounds of the per-round mean per model).  z=True: item-level z-normalization within (game_type, size) first
    (all items of the file, ddof=1), then the mean over the items of the match (the construction of UnitedMetrics)."""
    d = load_items(attr)
    if z:
        d["value"] = d.groupby(["game_type", "size"]).value.transform(lambda s: (s - s.mean()) / s.std())
        return d.groupby(MATCH + ["agent_model"], as_index=False).value.mean()
    r = d.groupby(MATCH + ["round", "agent_model"], as_index=False).value.mean()
    return r.groupby(MATCH + ["agent_model"], as_index=False).value.mean()


def match_table(z=True):
    """Match x agent model table with the six attributes (columns = ATTRS)."""
    out = None
    for a in ATTRS:
        m = match_level(a, z).rename(columns={"value": a})
        out = m if out is None else out.merge(m, on=MATCH + ["agent_model"], how="outer")
    return out


def config_z(raw_match=None):
    """Agent x configuration z-scores of the match-level raw means (z across the 8 agents of a configuration, ddof=0); the construction of zscores_by_config.csv."""
    m = raw_match if raw_match is not None else match_table(z=False)
    cell = m.groupby(["game_type", "size", "agent_model"])[ATTRS].mean().reset_index()
    for a in ATTRS:
        g = cell.groupby(["game_type", "size"])[a]
        cell[a] = (cell[a] - g.transform("mean")) / g.transform(lambda s: s.std(ddof=0))
    return cell


def scores(cond="coms"):
    d = pd.read_csv(f"{D}game_scores_{cond}.csv", keep_default_na=False)
    d["roster"] = d.roster.map(json.loads)
    return d
