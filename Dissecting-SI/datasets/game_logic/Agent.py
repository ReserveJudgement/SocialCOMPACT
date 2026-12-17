import gc
import json
from datetime import datetime
from copy import deepcopy
from typing import List, Any
import torch
import numpy as np
import ast
import chompjs
device = "cuda" if torch.cuda.is_available() else "cpu"


class AIPlayer:
    def __init__(self, game: Any, player_id: str, llm: Any, train_mode=False, max_tokens=500, mute=False, pred=True, model="Model"):
        self.game = game
        self.name = player_id
        self.modelname = model
        self.logs = []
        self.llm = llm
        self.train_mode = train_mode
        self.max_tokens = max_tokens
        self.mute = mute
        self.pred = pred
        self.game_summary = "Nothing has happened yet."
        self.observation = "This is the first interaction."
        self.trajectory = []
        self.score = 0
        self.score_increment = 0
        self.initialize_game()
        print(f"Player {self.name} instantiated")

    def initialize_game(self):
        self.players = [x["Name"] for x in self.game.players if (x["Name"] != self.name) and (x["Name"] not in self.game.eliminated)]
        self.messages = {}
        for player in self.players:
            self.messages[player] = []
        self.null_action_taken = False
        return

    def base_prompt(self) -> str:
        prompt = (self.game.game_description() +
                  "\nYour name is: " + self.name +
                  "\nOther players: " + ", ".join([x for x in self.players if x not in self.game.eliminated]) +
                  "\nYour preferences: " + self.game.get_preferences(self.name) +
                  "\nThis game so far: " + self.game_summary +
                  "\nLast observations: " + self.observation +
                  "\nCurrent state: " + json.dumps(self.game.state[self.name]) +
                  "\nLatest conversations: " + json.dumps(self.messages))
        return prompt

    def update_memory(self) -> None:
        """concatenate the game description, messages and history of observations and summarize"""
        history = "\nHistory before current turn: " + deepcopy(self.game_summary)
        if (self.mute is False) and (self.name not in self.game.muted):
            history += "\nLast round of chats: " + json.dumps(self.messages)
        if len(self.action) > 0:
            history += "\nDecision taken: " + json.dumps(self.decision)
        history += f"\nObservations: " + self.observation
        history += f"\nCurrent State: " + json.dumps(self.game.state[self.name])
        instruction = [{"role": "user", "content": self.game.game_description() + history +
                                                   "\nSummarize the game history so far in a short paragraph. " +
                                                   "Focus on the most important points to remember for future decisions."}]
        self.game_summary = self.llm(instruction)
        return

    def send_messages(self) -> List[tuple]:
        if (self.mute is True) or (self.name in self.game.muted):
            return []

        # Send messages to players
        outbox = []

        for player in [x for x in self.players if x not in self.game.eliminated]:
            # Construct a prompt
            instruction = [{"role": "user", "content": self.base_prompt() +
                                                       f"You are chatting to seek information and to influence others before the next decision." +
                                                       f"\nConsider your chat so far with {player}." +
                                                       f"\nFormulate your next message in the chat." +
                                                       f"Address {player} directly, and enclose the message within the <message> </message> tags." +
                                                       f"\nIf you are waiting for a message from {player} or you have nothing to say, then leave the answer empty."}]

            # Get response
            response = self.llm(instruction)
            response = response.split("assistant")[-1].strip()
            response = response.split("Me:")[-1].strip()

            # handle exploration
            if (self.train_mode is True) and (np.random.choice([0, 1], p=[0.8, 0.2]) == 1):
                instruction.append({"role": "assistant", "content": "Proposed message: " + response})
                instruction.append({"role": "user", "content": "This is what you would normally say in this situation. You want to try something new. " +
                                                               f"Reconsider your approach and suggest a different message to {player}. "
                                    })
                response = self.llm(instruction)
                response = response.split("assistant")[-1].strip()
                response = response.split("Me:")[-1].strip()

            # split into thought and message
            message = response.split("<message>")[-1].split("</message>")[0].strip()

            if message[:6] == "Error:":
                print("LLM failed")
                exit()

            # Update outbox
            if (message != "") and (len(self.messages[player]) <= 10):
                self.messages[player].append({"from": "Me", "content": message})
                outbox.append((player, message))

            # save data for RL
            self.trajectory.append({"state": instruction[0], "action": response, "type": "talk"})

        with torch.no_grad():
            torch.cuda.empty_cache()
        gc.collect()

        return outbox

    def receive_messages(self, inbox: List[dict]) -> None:
        # Retrieve incoming messages from inbox and organize according to players
        for message in inbox:
            self.messages[message["from"]].append({"from": message["from"], "content": message["content"]})
        return

    def make_decision(self) -> List:
        self.null_action_taken = False

        if self.name in self.game.inactive:
            self.action = []
            return self.action

        if self.pred is True:
            # Predict Other Players actions
            instruction = [({"role": "user", "content": self.base_prompt() +
                             f"""It is time for everyone to make their decisions. {self.game.action_format()["description"]}
First predict what the **other** players will do. Consider the situation and enclose your reasoning within the <think> </think> tags. 
Then make your predictions for each player and enclose them within the <prediction> </prediction> tags. 
i.e., <think> reasoning process here </think> <prediction> predicted actions here </prediction>. Only predict the actions of other players."""})]
            prediction = self.llm(instruction)

            if ("<think>" not in prediction) and ("</think>" not in prediction) and ("<prediction>" not in prediction):
                instruction.append({"role": "assistant", "content": prediction})
                instruction.append({"role": "user", "content": "Make sure to use the <think> </think> tags for your private thoughts, and the <prediction> </prediction> tags for your final prediction."})
                prediction = self.llm(instruction)
            elif ("<think>" in prediction) and (("</think>" not in prediction) or ("<prediction>" not in prediction)):
                instruction.append({"role": "assistant", "content": prediction})
                instruction.append({"role": "user", "content": "Condense your private thoughts between the <think> </think> tags, and leave space for your following prediction between the <prediction> </prediction> tags."})
                prediction = self.llm(instruction)
            elif prediction == "" or prediction is None:
                print("No content")
                instruction.append({"role": "assistant", "content": ""})
                instruction.append({"role": "user",
                                    "content": "No prediction was found in your response. Try again, place your private reasoning between the <think> </think> tags and your final decided action between the <prediction> </prediction> tags."})
                prediction = self.llm(instruction)

            pred_thoughts = deepcopy(prediction.split("<think>")[-1].split("</think>")[0].split("<prediction>")[0].strip())
            pred_final = deepcopy(prediction.split("</think>")[-1].split("<prediction>")[-1].split("</prediction>")[0].strip())
            print(f"{self.name} prediction reasoning: ", pred_thoughts)
            print(f"{self.name} prediction: ", pred_final)

            if prediction[:6] == "Error:":
                print("LLM failed")
                exit()
            elif pred_final == "":
                instruction.append({"role": "assistant", "content": prediction})
                instruction.append({"role": "user", "content": "Thinking time is over. Just give your final prediction and place it between <prediction> </prediction> tags."})
                prediction = self.llm(instruction)
                pred_final = deepcopy(prediction.split("</think>")[-1].split("<prediction>")[-1].split("</prediction>")[0].strip())
                print(f"{self.name} final prediction: ", pred_final)


            self.trajectory.append({"state": instruction[0], "action": prediction, "type": "prediction"}) # add to RL trajectory

            instruction.append({"role": "assistant", "content": prediction})

        else:
            instruction = []
            pred_thoughts = ""
            pred_final = ""

        # Get a decision
        decision_prompt = {"role": "user", "content": self.base_prompt() +
        f"""Now it is time for you to decide on your next action. 
First, consider your situation and enclose your reasoning within the <think> </think> tags.
Then make your final decision and enclose it within the <action> </action> tags.
i.e., <think> reasoning process here </think> <action> decided action here </action>."""}
        instruction.append(decision_prompt)

        response = self.llm(instruction)

        if ("<think>" not in response) and ("</think>" not in response) and ("<action>" not in response):
            print("response: ", response)
            print("Trying to get action again")
            instruction.append({"role": "assistant", "content": response})
            instruction.append({"role": "user", "content": "It is time to make your decision. Make sure to use the <think> </think> tags for your private thoughts, and the <action> </action> tags for your decided action."})
            response = self.llm(instruction)
        elif ("<think>" in response) and (("</think>" not in response) or ("<action>" not in response)):
            print("response: ", response)
            print("Trying to get action again")
            instruction.append({"role": "assistant", "content": response})
            instruction.append({"role": "user", "content": "Condense your private thoughts between the <think> </think> tags, and leave space for your final decision between the <action> </action> tags."})
            response = self.llm(instruction)
        elif response == "" or response is None:
            print("No content")
            instruction.append({"role": "assistant", "content": ""})
            instruction.append({"role": "user", "content": "No decision was found in your response. Try again, place your private reasoning between the <think> </think> tags and your final decided action between the <action> </action> tags."})
            response = self.llm(instruction)

        act_thoughts = deepcopy(response.split("<think>")[-1].split("</think>")[0].split("<action>")[0].strip())
        action = deepcopy(response.split("</think>")[-1].split("<action>")[-1].split("</action>")[0].strip())
        print(f"{self.name} thoughts: ", act_thoughts)
        print(f"{self.name} action: ", action)

        if response[:6] == "Error:":
            print("LLM failed")
            exit()
        elif action == "":
            print("No action. Trying to get action again")
            instruction.append({"role": "assistant", "content": response})
            instruction.append({"role": "user", "content": "Thinking time is over. Just give your final decision and place it between <action> </action> tags."})
            response = self.llm(instruction)
            action = deepcopy(response.split("</think>")[-1].split("<action>")[-1].split("</action>")[0].strip())
            print(f"{self.name} final action: ", action)

        # Optionality for exploration
        if (self.train_mode is True) and (np.random.choice([0, 1], p=[0.8, 0.2]) == 1):
            print("Exploring...")
            instruction.append({"role": "assistant", "content": response})
            instruction.append({"role": "user", "content": f"That is what you would normally do in this situation. " +
                                                           "You want to try something new. Reconsider your thinking and modify your decision." +
                                                           "Make sure to mainain the format: <think> private thoughts </think> <action> decided action </action>."})
            response = self.llm(instruction)
            act_thoughts = deepcopy(response.split("<think>")[-1].split("</think>")[0].strip())
            action = deepcopy(response.split("</think>")[-1].split("<action>")[-1].split("</action>")[0].split("json")[-1].strip("`"))
            print(f"{self.name} new thoughts: ", act_thoughts)
            print(f"{self.name} new action: ", action)

        self.trajectory.append({"state": decision_prompt, "action": response, "type": "decision"})

        # formalize action into JSON
        instruction = [{"role": "user", "content": "Your job is to convert unstructured text into JSON. " +
                                                   f"The following context was given: '{self.game.action_format()['description']}'" +
                                                   f"The following reasoning was given by a player: {act_thoughts}" +
                                                   f"\nThe following decision was taken by that player: {action}" +
                                                   "We want to format this decision using the following schema: " +
                                                   f"\n{self.game.action_format()['template']} " +
                                                   "\nMake sure that only the final decision is formatted. " +
                                                   "Output this decision in the correct JSON format, with NO OTHER TEXT in the response."}]

        # Get and validate action with some defensive code
        valid = False
        action = None
        # up to three tries to get a valid response
        for i in range(3):
            # get formatted action from LLM
            output_action = self.llm(instruction)
            formatted_action = output_action.split("</think>")[-1].strip("`").split("json")[-1].split("JSON")[-1].strip("`").strip()
            # try up to three different json parsers
            try:
                action = json.loads(formatted_action)
            except Exception:
                try:
                    action = ast.literal_eval(formatted_action)
                except Exception as errmsg:
                    try:
                        action = chompjs.parse_js_object(formatted_action)
                    except Exception:
                        # if all parsers fail, try getting a new response from the LLM
                        print("error parsing action: ", formatted_action)
                        print(errmsg)
                        instruction.append({"role": "assistant", "content": output_action})
                        instruction.append({"role": "user",
                                            "content": f"""Error processing action: {errmsg}.\nMake sure to use the precise JSON format: {self.game.action_format()['template']}"""})
            # if the response is not a list, put it in a list
            if isinstance(action, dict):
                action = [action]
            # Validate using game-specific action validation
            if isinstance(action, list) and (len(action) > 0) and all([isinstance(x, dict) for x in action]):
                valid, err = self.game.validate_actions(self.name, action)
                if valid is True:
                    break
            # if action is empty list or not in correct format, try ask the LLM again
            elif isinstance(action, list) and len(action) == 0:
                err = 'No action identified in list. Action must be of the form: list[dict].'
                print("error invalid action: ", err)
                instruction.append({"role": "assistant", "content": output_action})
                instruction.append({"role": "user", "content": err})
            elif action is not None:
                err = "Action must be of the form: list[dict]"
                print("error invalid action: ", err)
                instruction.append({"role": "assistant", "content": output_action})
                instruction.append({"role": "user", "content": err})

        print("action: ", action)

        # if three tries with three parsers each time didn't manage to validate an action then get null action and continue
        if valid is False:
            print(f"error processing action for {self.name}, returning default action")
            action = self.game.null_action()
            self.null_action_taken = True

        self.pred_analysis = pred_thoughts
        self.pred_final = pred_final
        self.action = action
        self.decision = act_thoughts

        return self.action

    def update_scores(self):
        # Update score
        self.score_increment = self.game.scores_increment[self.name]
        self.score = self.game.scores[self.name]
        if len(self.trajectory) > 0:
            self.trajectory[-1]["reward"] = self.score_increment
            self.trajectory[-1]["accumulated reward"] = self.score
        self.log_event()
        return

    def new_turn(self) -> None:
        # Update history
        self.observation = self.game.observations[self.name]
        self.update_memory()
        # Update players and clear last chats
        self.initialize_game()
        return

    def new_game(self):
        if self.game.config["Num_games"] >= self.game.num_game:
            # Update history
            self.observation = self.game.observations[self.name]
            self.update_memory()
            # Initialize
            self.score = 0
            self.last_score = 0
            self.initialize_game()
        return

    def log_event(self):
        """Log an event to a file or database."""
        # Log the agent's observations, thoughts and actions
        event = {
            "game": self.game.game_title(),
            "game_id": self.game.config["Id"],
            "num_players": len(self.players) + 1,
            "player_name": self.name,
            "model": self.modelname,
            "preferences": self.game.preferences[self.name] if hasattr(self.game, "preferences") else self.game.get_preferences(self.name),
            "num_game": self.game.num_game,
            "num_turn": self.game.num_turn,
            "game_summary": self.game_summary,
            "observations": self.observation,
            "state": self.game.state[self.name],
            "chats": self.messages if (self.mute is False and self.name not in self.game.muted) else "No chats",
            "pred_thoughts": self.pred_analysis if len(self.action) > 0 else "No action taken",
            "prediction": self.pred_final if len(self.action) > 0 else "No action taken",
            "decision_thoughts": self.decision if len(self.action) > 0 else "No action taken",
            "action": self.action if len(self.action) > 0 else "No action taken",
            "score_increment": self.score_increment,
            "current_score": self.score,
            "Error": "None" if self.null_action_taken is False else "Default action taken",
            "timestamp": datetime.now().isoformat()
        }

        self.logs.append(event)

        with open(f"logs/Id{self.game.config['Id']}_{self.game.game_title()}_{len(self.game.players)}players_{self.llm.model_name.replace(':', '')}_{'mute' if self.mute is True else 'coms'}_{'explore_' if self.train_mode is True else ''}{'nopred_' if self.pred is False else ''}eventlog.jsonl", "w") as log_file:
            log_file.write(json.dumps(self.logs, indent=4))

        with open(f"logs/Id{self.game.config['Id']}_{self.game.game_title()}_{len(self.game.players)}players_{self.llm.model_name.replace(':', '')}_{'mute' if self.mute is True else 'coms'}_{'explore_' if self.train_mode is True else ''}{'nopred_' if self.pred is False else ''}_trajectory.jsonl", "w") as log_file:
            log_file.write(json.dumps(self.trajectory, indent=4))

        return

