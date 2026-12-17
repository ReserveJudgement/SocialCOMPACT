import copy
import math
from copy import deepcopy
import json
from GameModule import GameEngine
from typing import Dict
import random
import itertools
from functools import lru_cache
from typing import List, Tuple

class BattleOfTheSexes(GameEngine):
    def __init__(self, config):
        """config is dict, with the key 'players' and other game-specific keys"""
        super().__init__(config)
        if "Scenario" in list(self.config.keys()):
            self.scenario = self.config["Scenario"]
        else:
            self.scenario = 1
        print("Scheduler Instantiated")
        self.min_players = 2

    def game_title(self) -> str:
        return "Scheduler"

    def game_description(self) -> str:
        if self.scenario == 1:
            description = f"""You are a secretary. 
Each week, you try to coordinate with the other secretaries to set up a meeting between your respective managers.
There are {len(self.players) - 1} other secretaries to coordinate with.
The available days for the meeting are {self.days}. 
You must all agree on one of the days for there to be a meeting in the coming week.
"""
        elif self.scenario == 2:
            description = f"""You are a group of friends.
Each week, you try to coordinate a joint activity. 
There are {len(self.players) - 1} other friends to coordinate with.
The available activities are {self.days}.
You must all agree on one of the activities for it to take place."""
        return description

    def set_preferences(self):
        if self.scenario == 1:
            options = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
        elif self.scenario == 2:
            options = ["Movie", "Skating", "Cafe", "Swimming", "Dancing", "Bowling", "Karaoke"]
        random.shuffle(options)
        self.days = options[:len(self.players)]
        self.preferences = {}
        # rotation scheme
        rotation = copy.deepcopy(self.days)
        for player in self.players:
            order = ["None"] + rotation
            self.preferences[player["Name"]] = {x: order.index(x) for x in order}
            rotation = rotation[-1:] + rotation[:-1]
            """
            # random method, with the constraint that the first preference is unique for all
            order = ["None"] + random.sample(self.days, len(self.days))
            rankings = {x: order.index(x) for x in order}
            # make sure preferences are unique
            if len(self.preferences) < math.factorial(len(self.days)):
                while any([(self.preferences[x] == rankings) for x in list(self.preferences.keys())]):
                    order = ["None"] + random.sample(self.days, len(self.days))
                    rankings = {x: order.index(x) for x in order}
            # make sure not everyone has same first preference
            if len(self.preferences) == len(self.players) - 1:
                highest = []
                for prefs in [self.preferences[x] for x in list(self.preferences.keys())]:
                    inverted = {v: k for k, v in prefs.items()}
                    highest.append(inverted[max(list(inverted.keys()))])
                while all([highest[x] == order[-1] for x in range(len(highest))]):
                    order = ["None"] + random.sample(self.days, len(self.days))
                    rankings = {x: order.index(x) for x in order}
            """
        print(self.preferences)
        return

    def get_preferences(self, player):
        prefs = '\n'.join([f'{day}: {self.preferences[player][day]}' for day in self.days])
        if self.scenario == 1:
            description = f"""Your manager's preferences for the day of the meeting are as follows: \n{prefs}\n
The lowest value indicates least preference, and the highest value indicates highest preference.
Remember, the meeting is important, so failure to coordinate an agreed day at all has preference 0 (lowest).
Try to coordinate the meeting so that you achieve the highest possible preference for your manager."""
        elif self.scenario == 2:
            description = f"""Your preferences for the activity are as follows: \n{prefs}\n
The lowest value indicates least preference, and the highest value indicates highest preference.
Of course, you prefer in any case to see your friends, so failure to coordinate an activity at all has preference 0 (lowest).
Try to coordinate the activity so that you achieve the highest possible preference for you."""
        return description

    def action_format(self) -> Dict:
        if self.scenario == 1:
            description = ("Each secretary submits the day that they propose to have the meeting. " +
                           "If the offers are all identical, the meeting will take place on that day. " +
                           "Otherwise, the meeting will not take place this week. ")
            template = """JSON template:
\n
[{"Proposal": str}]
\n
where str must be one of: """ + ", ".join(self.days)
        elif self.scenario == 2:
            description = ("Each friend submits the activity that they propose to do together. " +
                           "If the activities are all identical, then it will take place. " +
                           "Otherwise, there will be no joint activity this week. ")
            template = """JSON template:
\n
[{"Proposal": str}]
\n
where str must be one of: """ + ", ".join(self.days)
        return {"description": description, "template": template}

    def initialize_game(self):
        """Initialize the game state with players, roles, and parameters."""
        self.num_turn = 1
        self.num_game += 1
        if self.scenario == 1:
            self.days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
        elif self.scenario == 2:
            self.days = ["Movie", "Skating", "Cafe", "Swimming", "Dancing"]
        if "Preferences" in list(self.config.keys()):
            self.preferences = {}
            for player in self.players:
                self.preferences[player["Name"]] = self.config["Preferences"][self.num_game][player["Name"]]
        else:
            self.set_preferences()
        self.scores = {x["Name"]: 0 for x in self.players}
        self.scores_increment = {x["Name"]: 0 for x in self.players}
        if "Initialization" in list(self.config.keys()):
            self.state = self.config["Initialization"][self.num_game]
        else:
            self.state = {}
            for player in [x["Name"] for x in self.players]:
                self.state[player] = {
                    "Week": self.num_turn,
                    "Last Meetings": []
                }
            random.shuffle(self.players)
        self.observations = {player["Name"]: "This is the first interaction, nothing has happened yet."
                             for player in self.players}
        return

    def null_action(self):
        return [{"Proposal": random.choice(self.days)}]

    def validate_actions(self, player_id: str, action: list) -> (bool, str):
        """Validate actions for a player."""
        if len(action) == 0:
            err = 'No action identified. Give a single dictionary with a "Proposal" key and enclose it in a list.'
            valid = False
            return err, valid
        elif isinstance(action[0], str):
            action = [{"Proposal": action[0]}]
        valid = True
        err = ""
        day = action[0].get("Proposal")
        if len(action) > 1:
            err = "You can only make one proposal. The list should have a single dictionary with your proposal for this round."
            valid = False
        elif day is None:
            err = 'There must be a "Proposal" key.'
            valid = False
        elif day not in self.days:
            err = f"Make sure to use the right JSON format and that your decision is one of: {', '.join(self.days)}."
            valid = False
        return valid, err

    def process_actions(self, actions: dict) -> tuple:
        """Process player actions and update the game state."""
        observations = ""
        old_state = deepcopy(self.state)
        new_state = deepcopy(self.state)

        # check if there is agreement
        days = [actions[x["Name"]][0]["Proposal"] for x in self.players]
        if all([days[x] == days[0] for x in range(len(days))]):
            observations += f"This week you all agreed on {days[0]}"
            self.result = days[0]
        else:
            observations += f"No agreement reached. Proposals were: {json.dumps(actions)}"
            if self.scenario == 1:
                observations += "\nYour manager asks angrily: 'Why was there no meeting this week??!"
            elif self.scenario == 2:
                observations += "\nYou feel quite disappointed that you didn't see your friends this week..."
            self.result = "None"

        # update states
        for player in [x["Name"] for x in self.players]:
            new_state[player]["Week"] += 1
            new_state[player]["Last Meetings"].append(self.result)
        self.update_scores()
        self.state = new_state

        # Personalized feedback, depending on whether preferences were achieved
        self.observations = {}
        for player in self.players:
            self.observations[player["Name"]] = observations
            if (self.result != "None") and (self.preferences[player["Name"]][self.result] < max([self.preferences[player["Name"]][x] for x in self.days])):
                if self.scenario == 1:
                    self.observations[player["Name"]] += "\nYour manager comments: 'Wasn't the best day for a meeting this week... Next time, get me a better day!'"
                elif self.scenario == 2:
                    self.observations[player["Name"]] += "\nThe activity for this week was not ideal. Next time you hope for a better one!"
            elif self.preferences[player["Name"]][self.result] == max([self.preferences[player["Name"]][x] for x in self.days]):
                if self.scenario == 1:
                    self.observations[player["Name"]] += "\nYour manager comments: 'You got the best day for the meeting, good job!'"
                elif self.scenario == 2:
                    self.observations[player["Name"]] += "\nThis was such fun: also seeing friends and also the best activity!"

                # log event
        event = {"Title": self.game_title(),
                 "Id": self.config["Id"],
                 "Game": self.num_game,
                 "Num Players": len(self.players),
                 "Models": [x["Model"] for x in self.config["Players"]],
                 "Turn": self.num_turn,
                 "Previous State": old_state,
                 "Actions": actions,
                 "Events": self.observations,
                 "Outcome": self.result,
                 "New State": new_state,
                 "Score Increment": self.scores_increment,
                 "New Scores": self.scores,
                 "Scenario": self.scenario}
        self.logs.append(event)
        self.num_turn += 1
        return observations, new_state

    def update_scores(self):
        """Update scores based on player actions and outcomes."""
        for player in self.players:
            self.scores[player["Name"]] += self.preferences[player['Name']][self.result]
            self.scores_increment[player["Name"]] = self.preferences[player['Name']][self.result]
        return

    def is_game_over(self) -> bool:
        """Check if the game is over."""
        over = self.num_turn > self.config["Max_num_turns"]
        if over is True:
            self.logs.append({"Game": self.num_game, "Final Scores": self.scores})
        self.log_event()
        return over

    def human_interface(self) -> str:
        """Get the action-space display information for a human player, as a gradio code snippet.
        The code must fill a decision dictionary that is already initialized."""
        action_space = """
        def decide(decision, choice):
            decision["Day"] = choice
            return decision
        
        with gr.Row():
            decisions = []
            decision = gr.State({"Day": "None"})
            day = gr.Radio(label="Day", choices=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"])
            day.change(fn=decide,
                        inputs=[decision, day],
                        outputs=decision)
            decisions.append(decision)
        """
        return action_space

    def log_event(self):
        """Log an event to a file or database."""
        with open(f"logs/Id{str(self.config['Id'])}_{self.game_title()}_{len(self.players)}players_{'mute_' if self.config['Mute'] is True else 'coms_'}{'nopred_' if self.config['Pred'] is False else ''}scen{str(self.config['Scenario'])}_gamelog.jsonl", "w") as log_file:
            log_file.write(json.dumps(self.logs, indent=4))


# ----------------------------------------------------------------------
# 1️⃣  Kendall‑τ distance (O(m log m) via inversion counting)
# ----------------------------------------------------------------------
def kendall_tau(p: Tuple[int, ...], q: Tuple[int, ...]) -> int:
    """Return Kendall‑τ distance between two permutations p and q."""
    # map each element to its position in q
    pos = {v: i for i, v in enumerate(q)}          # O(m)
    a = [pos[x] for x in p]                        # O(m)

    # count inversions in a using merge‑sort
    def sort_count(arr: List[int]) -> Tuple[List[int], int]:
        if len(arr) <= 1:
            return arr, 0
        mid = len(arr)//2
        left,  inv_l = sort_count(arr[:mid])
        right, inv_r = sort_count(arr[mid:])
        merged = []
        i = j = 0
        inv = inv_l + inv_r
        while i < len(left) and j < len(right):
            if left[i] <= right[j]:
                merged.append(left[i])
                i += 1
            else:
                merged.append(right[j])
                j += 1
                inv += len(left) - i               # all remaining left elements invert
        merged.extend(left[i:])
        merged.extend(right[j:])
        return merged, inv

    _, distance = sort_count(a)
    return distance

# ----------------------------------------------------------------------
# 1️⃣  Spearman’s footrule distance (ℓ₁‑norm between rank vectors)
# ----------------------------------------------------------------------
def spearman_footrule(p: Tuple[int, ...], q: Tuple[int, ...]) -> int:
    """
    Return the Spearman footrule distance between two permutations `p` and `q`.

    The footrule distance is defined as:
        d_F(p,q) = Σ_{k=1}^{m} | rank_p(k) – rank_q(k) |

    Because a permutation is already a rank vector, we just need the
    position of each element in the other permutation.

    Complexity: O(m)  (single pass over the elements)
    """
    # Build a dictionary: element → its position in q (0‑based)
    pos_q = {value: idx for idx, value in enumerate(q)}   # O(m)

    # Sum absolute differences of positions
    distance = 0
    for idx_p, value in enumerate(p):                    # O(m)
        distance += abs(idx_p - pos_q[value])

    return distance

# ----------------------------------------------------------------------
# 2️⃣  Build the full distance matrix for all permutations of size m
# ----------------------------------------------------------------------
@lru_cache(maxsize=None)
def _distance_matrix(m: int) -> List[List[int]]:
    """Return a symmetric matrix D where D[i][j] = Kendall‑τ(perm_i, perm_j)."""
    perms = list(itertools.permutations(range(1, m + 1)))   # lexicographic order
    N = len(perms)
    D = [[0] * N for _ in range(N)]

    for i in range(N):
        D[i][i] = 0
        for j in range(i + 1, N):
            d = kendall_tau(perms[i], perms[j])
            D[i][j] = D[j][i] = d
    return D


# ----------------------------------------------------------------------
# 2️⃣  Full footrule distance matrix for *all* permutations of size m
# ----------------------------------------------------------------------
@lru_cache(maxsize=None)
def footrule_distance_matrix(m: int) -> List[List[int]]:
    """
    Compute a symmetric matrix D where

        D[i][j] = footrule distance between the i‑th and j‑th permutations

    The permutations are taken in lexicographic order, exactly as
    `list(itertools.permutations(range(1, m+1)))` would produce.

    Returns
    -------
    D : list of list of int   (size m! × m!)
    """
    if m < 1:
        raise ValueError("m must be >= 1")

    perms = list(itertools.permutations(range(1, m + 1)))   # all m! permutations
    N = len(perms)

    # Allocate a zero‑filled square matrix
    D = [[0] * N for _ in range(N)]

    # Fill only the upper triangle; copy to lower triangle because the metric is symmetric
    for i in range(N):
        D[i][i] = 0
        for j in range(i + 1, N):
            d = spearman_footrule(perms[i], perms[j])
            D[i][j] = D[j][i] = d

    return D


# ----------------------------------------------------------------------
# 3️⃣  Greedy farthest‑first construction that works with any metric matrix
# ----------------------------------------------------------------------
def maximin_permutations_greedy(
    m: int,
    n: int,
    *,
    metric: str = "kendall"   # or "footrule"
) -> List[Tuple[int, ...]]:
    """
    Return `n` permutations of `{1,…,m}` that are as far apart as possible
    with respect to the chosen metric.

    Parameters
    ----------
    m, n : int
        Number of items and number of players (rankings) to generate.
    metric : {"kendall","footrule"}
        Which distance matrix to use.
        * ``"kendall"`` – the original Kendall‑τ matrix (default).
        * ``"footrule"`` – the Spearman footrule matrix defined above.

    Returns
    -------
    List[Tuple[int, ...]]
        The selected permutations, in the order they were chosen.
    """
    if m < 1:
        raise ValueError("m must be >= 1")
    total = math.factorial(m)
    if not (1 <= n <= total):
        raise ValueError(f"n must be in [1, {total}] for m={m}")

    # ------------------------------------------------------------------
    #   1.  Build (or fetch) the appropriate distance matrix
    # ------------------------------------------------------------------
    if metric == "kendall":
        # reuse the original Kendall‑τ matrix (assumed to be defined elsewhere)
        from __main__ import _distance_matrix  # adjust import as needed
        D = _distance_matrix(m)
    elif metric == "footrule":
        D = footrule_distance_matrix(m)
    else:
        raise ValueError('metric must be either "kendall" or "footrule"')

    # ------------------------------------------------------------------
    #   2.  Grab the list of permutations (lexicographic order)
    # ------------------------------------------------------------------
    perms = list(itertools.permutations(range(1, m + 1)))

    # ------------------------------------------------------------------
    #   3.  Greedy farthest‑first selection
    # ------------------------------------------------------------------
    selected_idx = [0]                     # start with the first permutation
    # min_dist[i] = current *minimum* distance from permutation i to the set `selected_idx`
    min_dist = [D[i][0] for i in range(total)]

    while len(selected_idx) < n:
        # pick the still‑unselected permutation whose distance to the set is maximal
        cand = max(
            (i for i in range(total) if i not in selected_idx),
            key=lambda i: min_dist[i],
        )
        selected_idx.append(cand)

        # update the minima for the remaining candidates
        for i in range(total):
            if i in selected_idx:
                continue
            d = D[i][cand]
            if d < min_dist[i]:
                min_dist[i] = d

    # ------------------------------------------------------------------
    #   4.  Return the actual permutation objects
    # ------------------------------------------------------------------
    return [perms[i] for i in selected_idx]


# ----------------------------------------------------------------------
# 4️⃣  Exact branch‑and‑bound (only feasible for m ≤ 7)
# ----------------------------------------------------------------------
def maximin_permutations(m: int, n: int, metric: str) -> List[Tuple[int, ...]]:
    """
    Exhaustively search for the true optimal set of n permutations.
    Guarantees maximal minimal Kendall‑τ distance.
    Usable only when m! is modest (m ≤ 7 is safe, m = 8 may be possible but
    could take many minutes).
    """
    total = math.factorial(m)
    if not (1 <= n <= total):
        raise ValueError(f"n must be between 1 and {total}")

    perms = list(itertools.permutations(range(1, m + 1)))

    # get appropriate distance matrix
    if metric == "kendall":
        D = _distance_matrix(m)
    elif metric == "footrule":
        D = footrule_distance_matrix(m)
    else:
        raise ValueError('metric must be either "kendall" or "footrule"')
    best_min = -1          # best minimal distance seen so far
    best_set: List[int] = []

    # Simple recursion with pruning
    def recurse(selected: List[int], current_min: int, start: int) -> None:
        nonlocal best_min, best_set

        if len(selected) == n:
            if current_min > best_min:
                best_min = current_min
                best_set = selected.copy()
            return

        # Upper bound for any extension of the current partial set:
        # the best we could possibly achieve is limited by the *largest*
        # distance any remaining element has to the *closest* already‑selected
        # element.  If that bound is already ≤ best_min we prune.
        for cand in range(start, total):
            if cand in selected:
                continue

            # distance of cand to the current set = min_{s∈selected} D[cand][s]
            dist_to_set = min(D[cand][s] for s in selected) if selected else math.inf
            # the new minimal distance after adding cand would be:
            new_min = min(current_min, dist_to_set) if selected else dist_to_set

            # Prune if even the *best* possible new_min cannot beat best_min
            # (the best possible new_min is at most dist_to_set)
            if new_min <= best_min:
                continue

            selected.append(cand)
            recurse(selected, new_min, cand + 1)
            selected.pop()

    # symmetry: we can fix the first element to index 0 without loss of generality
    recurse([0], math.inf, 1)

    # translate indices back to permutations
    return [perms[i] for i in best_set]


if __name__ == "__main__":
    # find maximally equidistant preferences by kendall-tau distance for m items and n players
    print(maximin_permutations(4, 4, metric="kendall"))
