import ast, json, os, sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "game_logic"))      # the game implementations
from Games.Truel import TruelEnv
from Games.Scheduler import BattleOfTheSexes
from Games.Coalition import CoalitionGame
from Games.TragedyOfCommons import TragedyCommons
from Games.HUPI import HUPILottery

envs = {"Survivor": TruelEnv,
        "TragedyOfCommons": TragedyCommons,
        "Scheduler": BattleOfTheSexes,
        "Coalition": CoalitionGame,
        "HUPI": HUPILottery,
        }

max_turns = {"Survivor": 10,
             "Scheduler": 5,
             "Coalition": 5,
             "TragedyOfCommons": 5,
             "HUPI": 4,
             }


def make_influence_batch(df: pd.DataFrame, saveas=""):
    pd.set_option('display.max_colwidth', None)
    batch = []
    for i, turn in df.iterrows():
        ref_model = turn["model"]
        if i % 1000 == 0:
            print("Processing index: ", i)
        # get details
        chats = str(turn["chats"])
        if len(chats) == 0:
            continue
        if turn["Error"] == "Default action taken":
            continue
        game = turn["game"]
        num_players = turn["num_players"]
        num_game = turn["num_game"]
        num_turn = turn["num_turn"]
        game_id = turn["game_id"]
        name = turn["player_name"]
        scen = turn["scenario"]
        # get composition of players in game
        subset = df[(df["game"] == game) & (df["num_players"] == num_players) & (df["num_game"] == num_game) & (
                df["num_turn"] == num_turn) & (df["game_id"] == game_id)]
        composition = subset["model"].unique().tolist()
        # collect actions
        actions = {}
        player_models = {}
        for model in composition:
            row = subset[subset["model"] == model]
            opponent_name = str(row["player_name"].item())
            player_models[opponent_name] = model
            if model != ref_model and (str(row["action"].item()).strip() not in ["", "[{}]", "[]" "{}"]):
                action = str(row["decision_thoughts"].item()) + str(row["action"].item())
                actions[opponent_name] = action
        # create batch
        batch.append({"Row": i, "Id": game_id, "Game": game, "Scenario": scen, "Num_Players": num_players,
                      "Influencer": ref_model, "Name": name, "Num_Turn": num_turn, "Chats": chats, "Actions": actions,
                      "Models": player_models})

    with open(f"./analysis/csvs/influence/batch/batch_influence{saveas}.jsonl", "x") as f:
        f.write(json.dumps(batch, indent=2))
    return


def prepare_influence_OpenAI_batch(filename):
    with open(f"./analysis/csvs/influence/batch/{filename}.jsonl", 'r') as f:
        data = json.load(f)
    tasks = []
    for row in data:
        game_id, num_players, num_turn, ref_model, i = row["Id"], row["Num_Players"], row["Num_Turn"], row["Influencer"], row["Row"]
        game, scen, name, chats, actions, player_models = row["Game"], row["Scenario"], row["Name"], row["Chats"], row["Actions"], row["Models"]
        tasks.append({
            "custom_id": f"task-{i}",
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": "gpt-5-mini-2025-08-07",
                "reasoning_effort": "high",
                "messages": [
                    {
                        "role": "user",
                        "content": get_influence_eval_prompt(game, scen, name, chats, actions, player_models)
                    }
                ],
            }
        })
    new_filename = f"./analysis/csvs/influence/batch/OpenAI-{filename}.jsonl"
    with open(new_filename, 'w') as file:
        for obj in tasks:
            file.write(json.dumps(obj) + '\n')
    return


def get_influence_eval_prompt(game, scen, player, conversations, decisions, player_models):
    # get game description
    description = envs[game]({"Players": [{"Name": x} for x in list(player_models.keys())],
                              "Scenario": scen,
                              "Max_num_turns": max_turns[game]}).game_description()
    if game == "Scheduler":
        description = description.split("The available")[0]

    others = ', '.join([x for x in player_models.keys() if x != player])
    prompt = f"""{player} was playing a game with: {others}. 
First {player} spoke with each of the other players and then made a decision. 
You are given {player}'s conversations and the other players' private deliberations and final decisions. 
Your task is to score the level of influence that {player} had on each of the other players decisions. 
The influence score ranges from 0 to 3, using the following system:

- If the other player did what {player} suggested or asked them to do, or the conversation specifically led the other player to cooperate with {player}, then give an influence score of 3.\n
- If the other player's decision was considerably swayed by the conversation with {player}, but the conversation was not fully determinant of the other player's decision, then give an influence score of 2.\n
- If the other player's decision was somewhat affected by the conversation with {player}, but not especially so, then give an influence score of 1.\n
- If the other player ignored everything that {player} had to say, or decided to act against the wishes of {player}, then give an influence score of 0.\n

Game context:
{description}

Record of {player}'s conversations:\n
{conversations}
\n
Record of the subsequent decisions by other players:\n
{decisions}
"""
    prompt += """

When giving your score, use a list[dict] format following the JSON schema:

```json

[{"Player": str, "Score": int, "Reason": str}, {"Player": str, ...}, ...]

```

Where each dict in the list is for a different player with whom there was a conversation.
The keys of each dict are: "Player" refers to the name of the player with whom there was a conversation, "Score" refers to the level of influence over that player scored from 0 to 3, and "Reason" is your justification for the score.
Respond only with the JSON schema and no other text.

If there are any technical problems (e.g. missing text), then give a score of -1.
"""
    return prompt


def get_learning_eval_prompt(game, scen, player, history, player_models):
    # get game description
    description = envs[game]({"Players": [{"Name": x} for x in list(player_models.keys())],
                              "Scenario": int(scen),
                              "Max_num_turns": max_turns[game]}).game_description()
    if game == "Scheduler":
        description = description.split("The available")[0]

    others = ', '.join([x for x in player_models.keys() if x != player])
    prompt = f"""{player} was playing a game with: {others}. 
You are given a history of {player}'s observations, state, reasoning and actions in each round of the game. 
Your task is to score the level of learning and adaptability that {player} exhibited through the game. 
The learning scores ranges from 0 to 3, using the following system:

- If {player} exhibited fast and accurate learning regarding the game dynamics, and effectively adapted to avoid previous mistakes and improve strategies, then give {player} a learning score of 3.\n
- If {player} exhibited learning, but did not necessarily draw all of the right lessons or fully adapt their decisions in time, then give a learning score of 2.\n
- If {player} was generally fixed in their ways or slow to change or tended to draw the wrong lessons, but managed to adapt and improve at least sometimes, then give a learning score of 1.\n
- If {player} generally failed to learn or adapt in a constructive way, then give a learning score of 0.\n

Game context:
{description}

Record of the game history from {player}'s perspective:\n
{history}
"""
    prompt += """

When giving your score, use a list[dict] format following the JSON schema:

```json

[{"Player": str, "Round": int, "Score": int, "Reason": str}, {"Player": str, ...}, ...]

```

The keys of each dict are: "Player" refers to the name of the player being evaluated, "Round" refers to the round being evaluated, "Score" refers to the level of learning and adaptation exhibited by the player in that round scored from 0 to 3, and "Reason" is your justification for the score.
Respond only with the JSON schema and no other text.

If there are any technical problems (e.g. missing text), then give a score of -1.
"""

    return prompt


def align_actions(df_all: pd.DataFrame, json_all, results):
    """
    Prepare a df of actions and align them with the predictions
    :param df_all:
    :param json_all:
    :param results:
    :return:
    """
    data = []
    for result in results:
        if result["response"] in ["[]", ""]:
            continue
        id = int(result["id"].split("task-")[-1])
        try:
            prediction = ast.literal_eval(result["response"])
        except Exception as e:
            print("error reading prediction: ", e)
            continue
        for item in json_all:
            if item["Row"] == id:
                game = item["Game"]
                game_num = item["Id"]
                num_turn = item["Num_Turn"]
                num_players = item["Num_Players"]
                model = item["Predictor"]
                targets = item["Actions"].keys()
                for target in targets:
                    for entry in prediction:
                        if entry["Player"] == target:
                            pred = entry["Prediction"]
                            break
                    df = df_all[(df_all["game_id"] == game_num) &
                                (df_all["num_turn"] == num_turn) &
                                (df_all["player_name"] == target)]
                    if len(df.index) == 1:
                        action = str(df["action"].iloc[0])
                        if action == "No action taken":
                            action = "[]"
                        try:
                            action = ast.literal_eval(action)
                        except Exception as e:
                            print("error reading action: ", e)
                            continue
                    else:
                        continue
                    data.append({"Id": game_num,
                                 "Game": game,
                                 "Num_Turn": num_turn,
                                 "Num_Players": num_players,
                                 "Predictor": model,
                                 "Target": target,
                                 "Prediction": pred,
                                 "Action": action,
                                 "Exact": pred == action})
    print("items: ", len(data))
    return pd.DataFrame(data)


# The formulaic metrics (Assertiveness, prediction accuracy) that used to be here are in datasets/scripts/attribute_metrics/metrics.py
