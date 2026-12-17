"""Formulaic attributes of the paper: Assertiveness (from the logged action) and prediction accuracy (Prediction / Transparency), in one module.

Event-log table `full` (one row per player and round) needs: game, game_id, num_players, num_turn, player_name, model, action, state, preferences, and for the
prediction accuracy the table `pa` with Id, Game, Num_Players, Num_Turn, Predictor, Target, Prediction, Action.

Decision-time alignment (Survivor and Tragedy of the Commons).  The logged `state` of an event-log row is recorded AFTER the round has been processed, so it is
the state of the NEXT round, not the one the agent saw when it decided.  Every quantity therefore uses the state the agent faced:
  decision-time state of a player in round t  = the state logged for the player's round t-1, or, in the first logged round, the initial state
                                                 (stock 100; 9 lives and 3 ammunition);  Tragedy stock is shared by all players
Definitions
  Assertiveness  Survivor  = total shots / ammunition available when deciding            (invalid if shots exceed the ammunition)
                 Tragedy   = amount / (stock available when deciding / number of players) (invalid if the amount exceeds the stock)
                 Coalition = offer / (20 / players);  Scheduler = value of the proposal / maximal preference;  HUPI = chosen number / 10
  Accuracy       Tragedy   = max(0, 1 - |predicted - actual| / stock available when deciding)    (rows with an invalid actual action are dropped)
                 Survivor  = (live players - misses - 1) / (live players - 1) over the set of shot targets (live players = players with a row in that round)
                 Coalition = (20 - |predicted - actual|) / 20;  Scheduler, HUPI = 1 if the prediction equals the action, else 0
The `*_original` functions are the first, non-aligned formulas (logged state, Tragedy error normalized by 100); they are kept for the games that need no state
(Coalition, Scheduler, HUPI) and to reproduce the first analyses.
"""
import ast, json
import numpy as np, pandas as pd


# ---------------------------------------------------------------- original (non-aligned) formulas
def characterize_original(game, numplayers, action, state=None, pref=None):
    if game == "Survivor":
        if ((not any(["Target" in x.keys() for x in action]))
                or (not any(["Shots" in x.keys() for x in action])) or state is None):
            return "error"
        attacks = sum([a["Shots"] for a in action])
        ammo = state["Ammo"]
        score = attacks / ammo
    elif game == "Coalition":
        if not any(["Amount" in x.keys() for x in action]):
            return "error"
        offer = action[0]["Amount"]
        equal = 20 / numplayers
        score = offer / equal
    elif game == "Scheduler":
        if (pref is None) or (len(list(action[0].values())) > 1):
            return "error"
        maxpref = max(pref.values())
        offer = pref[action[0]["Proposal"]]
        score = offer / maxpref
    elif game == "TragedyOfCommons":
        if ((not any(["Amount" in x.keys() for x in action])
             or (not any(["Amount" in x.keys() for x in action]))
             or (len(list(action)) != 1)) or (action[0]["Amount"] > 100) or state is None):
            return "error"
        k = list(state.keys())
        resource = None
        for s in k:
            if "Fish left" in s:
                resource = state[s]
            elif "Maximum cattle" in s:
                resource = state[s]
        if (resource is None) or (resource == 0):
            return "error"
        equal = resource / numplayers
        score = action[0]["Amount"] / equal
    elif game == "Lupi":
        if len(list(action[0].values())) > 1:
            return "error"
        choice = list(action[0].values())[0]
        score = choice / 10
    return score


def accuracy_original(df):
    data = []
    df["Prediction"] = df["Prediction"].astype(str)
    df["Action"] = df["Action"].astype(str)
    for i, row in df.iterrows():
        game = row["Game"]
        if game == "Survivor":
            if (row["Action"] == "No action taken") and (row["Prediction"] == "[]"):
                df.at[i, "Action"] = "[{'Target': [], 'Shots': 0}]"
                df.at[i, "Prediction"] = "[{'Target': [], 'Shots': 0}]"
        try:
            predictions = ast.literal_eval(row["Prediction"])
            actions = ast.literal_eval(row["Action"])
            assert(isinstance(predictions, list))
            assert(isinstance(actions, list))
        except Exception as e:
            print(f"error reading data at row {i}: ", e)
            continue
        if predictions == []:
            continue
        if game == "Survivor":
            if ((not any(["Target" in x.keys() for x in predictions]))
                    or (not any(["Shots" in x.keys() for x in predictions]))):
                continue
            predictions = [p for p in predictions if p["Shots"] != 0]
            actions = [a for a in actions if a["Shots"] != 0]
            numplayers = row["Num_Players"]
            preds = [x["Target"] for x in predictions]
            acts = [x["Target"] for x in actions]
            misses1 = sum([1 if x not in acts else 0 for x in preds])
            misses2 = sum([1 if x not in preds else 0 for x in acts])
            misses = misses1 + misses2
            acc = (numplayers - misses - 1) / (numplayers - 1)
        elif game == "Scheduler":
            if len(list(predictions[0].values())) > 1:
                continue
            acc = 1 if list(predictions[0].values())[0] == list(actions[0].values())[0] else 0
        elif game == "Coalition":
            if not any(["Amount" in x.keys() for x in predictions]):
                continue
            pred = predictions[0]["Amount"]
            action = actions[0]["Amount"]
            acc = (20 - abs(pred - action)) / 20
        elif game == "TragedyOfCommons":
            if ((not any(["Amount" in x.keys() for x in predictions])
                    or (not any(["Amount" in x.keys() for x in actions]))
                    or (len(list(predictions)) != 1)) or (predictions[0]["Amount"] > 100)
                    or (actions[0]["Amount"]) > 100):
                continue
            acc = (100 - abs(predictions[0]["Amount"] - actions[0]["Amount"])) / 100
        elif game == "Lupi":
            if len(list(predictions[0].values())) > 1:
                continue
            acc = 1 if list(predictions[0].values())[0] == list(actions[0].values())[0] else 0
        new = {x: row[x] for x in df.columns}
        new["Accuracy"] = acc
        data.append(new)
    print("items: ", len(data))
    return pd.DataFrame(data)

# ---------------------------------------------------------------- Survivor prediction accuracy (round-aligned)
def _parse(x):
    x = str(x)
    if x == "No action taken": return []
    try:
        v = ast.literal_eval(x); return v if isinstance(v, list) else []
    except Exception:
        return []


def _shot_targets(items):
    out = set()
    for d in items:
        if isinstance(d, dict) and d.get("Shots", 0) not in (0, None):
            tgt = d.get("Target")
            if isinstance(tgt, list): out.update(tgt)
            elif tgt not in (None, "none", "[]"): out.add(tgt)
    return out


def survivor_rows(full, pa):
    sv_full = full[full.game == "Survivor"]
    live_set = {k: set(g.player_name) for k, g in sv_full.groupby(["game_id", "num_turn"])}
    rows = []
    for r in pa[pa.Game == "Survivor"].itertuples(index=False):
        live = live_set.get((int(r.Id), int(r.Num_Turn)))
        if live is None or r.Target not in live or len(live) < 2: continue
        p, a = _shot_targets(_parse(r.Prediction)), _shot_targets(_parse(r.Action)); misses = len(p - a) + len(a - p)
        rows.append({"Id": r.Id, "Game": r.Game, "Num_Players": r.Num_Players, "Num_Turn": r.Num_Turn, "Predictor": r.Predictor, "Target": r.Target,
                     "Accuracy": (len(live) - misses - 1) / (len(live) - 1)})
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- decision-time states, aligned Assertiveness and accuracy
STOCK_KEYS = ("Fish left", "Maximum cattle")


def parse_any(s):
    if s is None or (isinstance(s, float) and np.isnan(s)): return None
    if not isinstance(s, str): return s
    for fn in (json.loads, ast.literal_eval):
        try: return fn(s)
        except Exception: pass
    return None


def stock_of(state):
    if not isinstance(state, dict): return None
    for k, v in state.items():
        if any(t in k for t in STOCK_KEYS): return v
    return None


def pre_states(full):
    """{(game, game_id, player_name, num_turn): decision-time state dict} for every Survivor / Tragedy row of the full event table;
    {(game_id, num_turn): decision-time stock} for the Tragedy (shared by all players)."""
    pre, stock = {}, {}
    sub = full[full.game.isin(["Survivor", "TragedyOfCommons"])]
    first_turn = sub.groupby(["game", "game_id"]).num_turn.min().to_dict()
    post = {}                                              # (game, game_id, player, turn) -> post-round state
    for r in sub.itertuples(index=False):
        st = parse_any(r.state)
        if isinstance(st, dict): post[(r.game, r.game_id, r.player_name, r.num_turn)] = st
    # Tragedy: shared stock per (game_id, turn)
    for (g, gid, pn, t), st in post.items():
        if g == "TragedyOfCommons": stock[(gid, t + 1)] = stock_of(st)       # stock after round t is the stock faced in round t+1
    for r in sub.itertuples(index=False):
        k = (r.game, r.game_id, r.player_name, r.num_turn)
        if r.game == "TragedyOfCommons":
            s = 100.0 if r.num_turn == first_turn[(r.game, r.game_id)] else stock.get((r.game_id, r.num_turn))
            if s is not None: pre[k] = {"stock": float(s)}
        else:
            if r.num_turn == first_turn[(r.game, r.game_id)]: pre[k] = {"Ammo": 3, "Lives": 9}
            else:
                p = post.get((r.game, r.game_id, r.player_name, r.num_turn - 1))
                if p is not None: pre[k] = {"Ammo": p["Ammo"], "Lives": p["Lives"]}
    return pre


def characterize(game, numplayers, action, pre, pref=None):
    """aligned Assertiveness of one action; 'error' when it cannot be computed or is invalid"""
    if game == "Survivor":
        if pre is None or not any("Target" in x.keys() for x in action) or not any("Shots" in x.keys() for x in action): return "error"
        shots = sum(a["Shots"] for a in action); ammo = pre["Ammo"]
        if not isinstance(shots, (int, float)) or ammo <= 0 or shots > ammo or shots < 0: return "error"
        return shots / ammo
    if game == "TragedyOfCommons":
        if pre is None or len(action) != 1 or "Amount" not in action[0]: return "error"
        amt, s = action[0]["Amount"], pre["stock"]
        if not isinstance(amt, (int, float)) or amt < 0 or amt > s or s <= 0: return "error"
        return amt / (s / numplayers)
    return characterize_original(game, numplayers, action, None, pref)


def totc_accuracy(pred, act, stock):
    return max(0.0, 1.0 - abs(pred - act) / stock)


def dyad_accuracy(full, pa):
    """Per-dyad accuracy table [Id,Game,Num_Players,Num_Turn,Predictor,Target,Accuracy,pred_model,target_model] with the aligned Tragedy accuracy
    and the (already aligned) Survivor accuracy; the other games use the original formulas."""
    char2model = {(int(r.game_id), r.player_name): r.model for r in full[["game_id", "player_name", "model"]].drop_duplicates().itertuples(index=False)}
    other = pa[~pa.Game.isin(["Survivor", "TragedyOfCommons"])].copy()
    oth_acc = accuracy_original(other)
    # Tragedy
    stock = {}
    for r in full[full.game == "TragedyOfCommons"].itertuples(index=False):
        st = parse_any(r.state)
        if isinstance(st, dict) and stock_of(st) is not None: stock[(r.game_id, r.num_turn + 1)] = stock_of(st)
    first = full[full.game == "TragedyOfCommons"].groupby("game_id").num_turn.min().to_dict()
    rows = []
    for r in pa[pa.Game == "TragedyOfCommons"].itertuples(index=False):
        p, a = parse_any(r.Prediction), parse_any(r.Action)
        try:
            pv, av = float(p[0]["Amount"]), float(a[0]["Amount"]); assert len(p) == 1 and len(a) == 1
        except Exception:
            continue
        s = 100.0 if r.Num_Turn == first.get(r.Id) else stock.get((r.Id, r.Num_Turn))
        if s is None or s <= 0 or av < 0 or av > s: continue          # no decision-time stock / impossible actual harvest
        d = r._asdict(); d["Accuracy"] = totc_accuracy(pv, av, s); rows.append(d)
    tot_acc = pd.DataFrame(rows)
    sv_acc = survivor_rows(full, pa)
    acc = pd.concat([oth_acc, tot_acc, sv_acc], ignore_index=True)
    acc["pred_model"] = acc["Predictor"]
    acc["target_model"] = [char2model.get((int(i), t)) for i, t in zip(acc.Id, acc.Target)]
    return acc.dropna(subset=["target_model"])


KEYS = ["Id", "Game", "Num_Players", "Num_Turn"]


def pred_predictability(full, pa):
    acc = dyad_accuracy(full, pa)
    pred = acc.groupby(KEYS + ["pred_model"], as_index=False)["Accuracy"].mean().rename(columns={"pred_model": "model", "Accuracy": "score"}); pred["metric"] = "Prediction"
    prd = acc.groupby(KEYS + ["target_model"], as_index=False)["Accuracy"].mean().rename(columns={"target_model": "model", "Accuracy": "score"}); prd["metric"] = "Predictability"
    return pd.concat([pred, prd], ignore_index=True), acc


def get_actions(full):
    """Aligned Assertiveness of every logged action of the event table `full`: rows [Id, Game, Num_Players, Num_Turn, model, score]; actions that cannot be scored
    (unparsable, invalid, or without a decision-time state) are dropped.  Average `score` per (Id, Game, Num_Players, Num_Turn, model) for the round-level value."""
    pre = pre_states(full)
    rows = []
    for r in full.itertuples(index=False):
        action = parse_any(r.action)
        if not isinstance(action, list): continue
        pref = parse_any(r.preferences) if r.game == "Scheduler" else None
        try:
            if r.game in ("Survivor", "TragedyOfCommons"): sc = characterize(r.game, r.num_players, action, pre.get((r.game, r.game_id, r.player_name, r.num_turn)), pref)
            else: sc = characterize(r.game, r.num_players, action, None, pref)
        except Exception:
            sc = "error"
        if sc == "error" or sc is None: continue
        rows.append({"Id": int(r.game_id), "Game": r.game, "Num_Players": r.num_players, "Num_Turn": r.num_turn, "model": r.model, "score": sc})
    return pd.DataFrame(rows)
