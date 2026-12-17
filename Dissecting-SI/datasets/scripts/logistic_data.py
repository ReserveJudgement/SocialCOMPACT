"""Pairs for the pairwise logistic win models, built ONLY from datasets/data/pairwise_advantage.csv (who beat whom) and the attribute files (the six attributes).

For every decisive comparison of the communication games (condition == coms, ties dropped) both orderings are returned (a, b) and (b, a):
  diff = attribute vector of a - attribute vector of b   (the six match-level item-z means of each agent in its own match, order METR)
  y    = 1 if a scored higher than b
  cross = False for a same-game comparison (id_a == id_b), True for a parallel comparison (id_a, id_b = the two matches)
Pairs are kept only when the attribute vectors of the agents are complete; a parallel comparison additionally requires every player of both matches to have a complete
vector.
Columns: Game, size, id_a, id_b, cross, diff, y, a (model), b (model).    Ids are game_ids (unique across the communication matches; asserted).
"""
import sys
import numpy as np, pandas as pd

sys.path.insert(0, "datasets/scripts")
from common import ATTRS, UM, match_table, D

METR = [UM[a] for a in ATTRS]                      # Influence, Assertiveness, Amenability, Learning, Prediction, Predictability(=Transparency)


def load_pairs():
    P = pd.read_csv(D + "pairwise_advantage.csv", keep_default_na=False); P = P[(P.condition == "coms") & (P.score1_z != P.score2_z)].copy()
    sc = pd.read_csv(D + "game_scores_coms.csv", keep_default_na=False)
    m = sc.drop_duplicates(["game_type", "size", "game_id"]); assert m.game_id.is_unique, "game_id must identify a communication match"
    T = match_table(z=True)
    V = np.round(T[ATTRS].values, 12)                                                 # rounding removes last-bit noise so that equal values stay tied
    vec = {(g, s, i, mo): row for g, s, i, mo, row in zip(T.game_type, T["size"], T.game_id, T.agent_model, V) if not np.isnan(row).any()}
    ok = {}                                                                          # match -> all its players have a complete vector
    for r in sc.itertuples(index=False): ok[(r.game_type, r.size, r.game_id)] = ok.get((r.game_type, r.size, r.game_id), True) and (r.game_type, r.size, r.game_id, r.agent_model) in vec
    rows = []
    for r in P.itertuples(index=False):
        same = r.comparison == "same_game"
        va, vb = vec.get((r.game_type, r.size, r.game_id_1, r.agent1_model)), vec.get((r.game_type, r.size, r.game_id_2, r.agent2_model))
        if va is None or vb is None: continue
        if not same and not (ok[(r.game_type, r.size, r.game_id_1)] and ok[(r.game_type, r.size, r.game_id_2)]): continue
        y = int(r.score1_z > r.score2_z); d = va - vb
        rows.append((r.game_type, r.size, r.game_id_1, r.game_id_2, not same, d, y, r.agent1_model, r.agent2_model))
        rows.append((r.game_type, r.size, r.game_id_2, r.game_id_1, not same, -d, 1 - y, r.agent2_model, r.agent1_model))
    return pd.DataFrame(rows, columns=["Game", "size", "id_a", "id_b", "cross", "diff", "y", "a", "b"])


if __name__ == "__main__":
    R = load_pairs(); print("ordered pairs:", len(R), "| same-game", int((~R.cross).sum()), "| parallel", int(R.cross.sum()))
