"""Shared machinery of the stochastic-agent study: one LLM seat ("AI") against (n-1) RandomAgent seats, no chat (Mute=True), prediction stage on (Pred=True).

Used by tournament_model_random_10seeds.py (LLM seat) and tournament_all_random_10seeds.py (games, sizes, z-score).  Needs the game logic of ../game_logic and, for the LLM seat,
an OpenAI-compatible API (OPENAI_BASE_URL, OPENAI_API_KEY; see ../game_logic/llm_client.py).
"""
import math, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "game_logic")); sys.path.insert(0, HERE)

from Games.Coalition import CoalitionGame
from Games.Lupi import LupiLottery
from Games.Scheduler import BattleOfTheSexes
from Games.TragedyOfCommons import TragedyCommons
from Games.Truel import TruelEnv
from Agent import AIPlayer
from LogicalAgents import RandomAgent, LogicalPlayer

AI_MODEL_NAME = "gpt-oss-120b"        # overridden per model by the callers
AI_LABEL = "AI"

# no per-agent / per-game log files (one log line per game is written by the callers)
LogicalPlayer.log_event = lambda self: None
AIPlayer.log_event = lambda self: None
for _cls in (CoalitionGame, LupiLottery, BattleOfTheSexes, TragedyCommons, TruelEnv):
    _cls.log_event = lambda self: None

GAMES = {                                   # name -> (class, max number of turns)
    "Coalition":        (CoalitionGame,     5),
    "Lupi":             (LupiLottery,       5),
    "Scheduler":        (BattleOfTheSexes,  5),
    "TragedyOfCommons": (TragedyCommons,    5),
    "Survivor":         (TruelEnv,         10),
}
SIZES = [2, 3, 4, 5]


def make_names(n):
    return [AI_LABEL] + [f"P{i}" for i in range(1, n)]


def make_config(game_name, n, run_id, max_turns):
    names = make_names(n)
    players = [{"Name": names[0], "Role": "AI", "Model": AI_MODEL_NAME, "Mute": True, "Pred": True}]
    for nm in names[1:]:
        players.append({"Name": nm, "Role": "Logical", "Model": "Logical", "Mute": True, "Pred": False})
    return {"Id": run_id, "Game": game_name, "Players": players, "Num_games": 1, "Max_num_turns": max_turns, "Scenario": 1, "Mute": True, "Pred": True}


def build_opponents(batch, names, game, seed):
    """{name: (label, agent)} for the n-1 non-AI seats; only the Random batch is part of the study."""
    assert batch == "Random", "only random opponents are included"
    return {nm: (batch, RandomAgent(game, nm, modelname=batch, seed=seed + 100 + i)) for i, nm in enumerate(names[1:], start=1)}


def run_one(game_class, game_name, n, run_id, seed, max_turns, batch, llm_model):
    """Play one game; returns (final scores {name: score}, number of turns, roles {name: label})."""
    random.seed(seed)
    game = game_class(make_config(game_name, n, run_id, max_turns))
    names = make_names(n)
    agents = {names[0]: AIPlayer(game, names[0], llm_model, mute=True, pred=True, model=AI_MODEL_NAME.replace(":", "").replace(".", ""))}
    roles = {names[0]: "AI"}
    for nm, (label, agent) in build_opponents(batch, names, game, seed).items():
        agents[nm] = agent; roles[nm] = label
    hard_cap, turn = max_turns * 3, 0
    while not game.is_game_over() and turn < hard_cap:
        turn += 1
        alive = [nm for nm in names if nm not in game.eliminated]
        if not alive: break
        game.process_actions({nm: agents[nm].make_decision() for nm in alive})
        for nm in alive: agents[nm].update_scores()
        if not game.is_game_over():
            for nm in alive: agents[nm].new_turn()
    return dict(game.scores), turn, roles


def zscore_within_game(scores, target):
    vals = list(scores.values()); m = sum(vals) / len(vals); var = sum((v - m) ** 2 for v in vals) / len(vals)
    return 0.0 if var < 1e-12 else (scores[target] - m) / math.sqrt(var)
