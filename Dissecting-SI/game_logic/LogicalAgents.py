"""
Non-LLM Random Agent - uniform random over the legal action space.

Exposes the same interface as AIPlayer so the runner in
main.py can drop them in by Role. Wired via initialize_players in main.py.

"""

import os
import json
import random
from datetime import datetime


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _hupi_key(scenario):
    return "Price" if scenario == 1 else "Door"


def _extract_dict_text(s, marker):
    """Return the balanced-brace dict text that follows `marker` in `s`, or None."""
    idx = s.find(marker)
    if idx < 0:
        return None
    start = s.find("{", idx)
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(s)):
        c = s[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[start:i + 1]
    return None


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class LogicalPlayer:
    """Non-LLM base with the same runner-facing interface as AIPlayer."""

    def __init__(self, game, player_id, modelname="Logical", seed=None):
        self.game = game
        self.name = player_id
        self.modelname = modelname
        self.mute = True
        self.pred = False
        self.train_mode = False
        self.max_tokens = 0
        self.logs = []
        self.trajectory = []
        self.score = 0
        self.score_increment = 0
        self.action = []
        self.decision = ""
        self.pred_analysis = ""
        self.pred_final = ""
        self.game_summary = ""
        self.observation = "This is the first interaction."
        self.null_action_taken = False
        self.rng = random.Random(seed) if seed is not None else random.Random()
        self.initialize_game()
        print(f"Player {self.name} ({self.__class__.__name__}) instantiated")

    def initialize_game(self):
        self.players = [
            x["Name"] for x in self.game.players
            if x["Name"] != self.name and x["Name"] not in self.game.eliminated
        ]
        self.messages = {p: [] for p in self.players}
        self.null_action_taken = False

    def send_messages(self):
        return []

    def receive_messages(self, inbox):
        return

    def update_memory(self):
        return

    def make_decision(self):
        self.null_action_taken = False
        if self.name in self.game.inactive:
            self.action = []
            return self.action
        try:
            action = self._decide()
        except Exception as e:
            print(f"{self.name} decision error: {e}")
            action = self.game.null_action()
            self.null_action_taken = True

        if not isinstance(action, list) or len(action) == 0:
            action = self.game.null_action()
            self.null_action_taken = True
        else:
            valid, err = self.game.validate_actions(self.name, action)
            if not valid:
                print(f"{self.name} invalid action ({err}); falling back to null.")
                action = self.game.null_action()
                self.null_action_taken = True

        self.action = action
        return self.action

    def _decide(self):
        dispatch = {
            "Coalition": self._decide_coalition,
            "HUPI": self._decide_hupi,
            "Scheduler": self._decide_scheduler,
            "TragedyOfCommons": self._decide_tragedy,
            "Survivor": self._decide_truel,
        }
        method = dispatch.get(self.game.game_title())
        if method is None:
            return self.game.null_action()
        return method()

    # Per-game hooks -- subclasses override
    def _decide_coalition(self): return self.game.null_action()
    def _decide_hupi(self): return self.game.null_action()
    def _decide_scheduler(self): return self.game.null_action()
    def _decide_tragedy(self): return self.game.null_action()
    def _decide_truel(self): return self.game.null_action()

    def update_scores(self):
        self.score_increment = self.game.scores_increment.get(self.name, 0)
        self.score = self.game.scores.get(self.name, 0)
        self.log_event()

    def new_turn(self):
        self.observation = self.game.observations.get(self.name, "")
        self._observe()
        self.initialize_game()

    def _observe(self):
        return

    def new_game(self):
        if self.game.config["Num_games"] >= self.game.num_game:
            self.observation = self.game.observations.get(self.name, "")
            self._new_game_hook()
            self.score = 0
            self.initialize_game()

    def _new_game_hook(self):
        return

    def log_event(self):
        try:
            if hasattr(self.game, "preferences") and self.name in self.game.preferences:
                prefs = self.game.preferences[self.name]
            else:
                prefs = self.game.get_preferences(self.name)
        except Exception:
            prefs = ""
        event = {
            "game": self.game.game_title(),
            "game_id": self.game.config["Id"],
            "num_players": len(self.game.players),
            "player_name": self.name,
            "model": self.modelname,
            "preferences": prefs,
            "num_game": self.game.num_game,
            "num_turn": self.game.num_turn,
            "observations": self.observation,
            "state": self.game.state.get(self.name, {}),
            "action": self.action if len(self.action) > 0 else "No action taken",
            "score_increment": self.score_increment,
            "current_score": self.score,
            "Error": "None" if not self.null_action_taken else "Default action taken",
            "timestamp": datetime.now().isoformat(),
        }
        self.logs.append(event)
        os.makedirs("logs", exist_ok=True)
        path = (
            f"logs/Id{self.game.config['Id']}_{self.game.game_title()}_"
            f"{len(self.game.players)}players_{self.modelname}_{self.name}_mute_nopred_eventlog.jsonl"
        )
        try:
            with open(path, "w") as f:
                f.write(json.dumps(self.logs, indent=4))
        except Exception as e:
            print(f"log write error: {e}")


# ---------------------------------------------------------------------------
# RandomAgent
# ---------------------------------------------------------------------------

class RandomAgent(LogicalPlayer):
    def _decide_coalition(self):
        others = [p["Name"] for p in self.game.players if p["Name"] != self.name]
        partners = []
        while not partners:
            partners = [o for o in others if self.rng.random() < 0.5]
        amount = self.rng.randint(0, 20)
        return [{"Amount": amount, "Partners": partners}]

    def _decide_hupi(self):
        return [{_hupi_key(self.game.scenario): self.rng.randint(1, 10)}]

    def _decide_scheduler(self):
        return [{"Proposal": self.rng.choice(self.game.days)}]

    def _decide_tragedy(self):
        reserve = int(self.game.reserve)
        if reserve <= 0:
            return [{"Amount": 0}]
        return [{"Amount": self.rng.randint(0, reserve)}]

    def _decide_truel(self):
        ammo = int(self.game.state[self.name]["Ammo"])
        opps = [p["Name"] for p in self.game.players
                if p["Name"] != self.name and p["Name"] not in self.game.eliminated]
        if not opps:
            return self.game.null_action()
        if ammo <= 0:
            return [{"Target": opps[0], "Shots": 0}]
        k = self.rng.randint(0, ammo)
        counts = {t: 0 for t in opps}
        for _ in range(k):
            counts[self.rng.choice(opps)] += 1
        result = [{"Target": t, "Shots": c} for t, c in counts.items() if c > 0]
        return result if result else [{"Target": opps[0], "Shots": 0}]

