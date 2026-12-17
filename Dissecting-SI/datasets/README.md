# Evaluation Datasets

Note: raw game logs are **not** included in this respository as they are too large.


**A match** is `(game_type, game_id, size)`. `game_id` is re-used across game types and, in the muted condition, across sizes, so the three fields together identify a match.
`size` is the STARTING number of players (Survivor shrinks during play). 
Game types: `Coalition`, `HUPI`, `Scheduler`, `Survivor`, `TragedyOfCommons`.
Models: `GPT-5`, `GeminiFlashLite`, `Kimi2`, `Qwen235`, `gpt-oss120b`, `gpt-oss20b`, `mistral-24b`, `qwen3-30b`.

## Files (`data/`)

| file | rows | content |
|---|---|---|
| `game_scores_coms.csv`, `game_scores_mute.csv` | 2,937 / 2,862 (928 / 900 matches) | one row per player of a match: `game_type, size, game_id, scenario, roster, agent_name, agent_model, score_raw, score_z` (+ `players_at_last_round`, `format_error`). `score_z` = z within (condition, game type, size), ddof=1 |
| `pca/si_pca_{summary,matrix,loadings,scree,agents,sensitivity}.csv` | – | the PCA tables of the SI (agent × configuration matrix, loadings with bootstrap CI, scree with permutation null, agent scores, sensitivity analyses, headline numbers) |
| `attributes/{influence,amenability,learning,prediction,transparency,assertiveness}.csv` | 25,985 / 25,985 / 10,753 / 23,546 / 23,546 / 11,048 | one row per item (round × agent, or round × agent × target for the dyadic attributes): `game_type, size, game_id, roster, round, agent_name, agent_model, target_name, target_model, value` |
| `pairwise_advantage.csv` | 24,238 | every comparison of two agents: `condition, game_type, size, comparison (same_game/parallel), game_id_1, game_id_2, agent1_name, agent1_model, agent2_name, agent2_model, opponents, score1_z, score2_z, score1_raw, score2_raw` |
| `win_prob/winprob_{coms,mute}{,_pairs,_means}.csv` | – | win-probability matrices, pair table (CI, p-values, 28 pairs) and model means with match-level bootstrap (B = 10,000) |
| `logistic/` | – | raw outputs of the logistic scripts (coefficient tests, bootstrap replicates `.npz`, rank check, 5-fold CV metrics) |
| `logistic_cv_results.csv` | 11 | 5-fold cross-validation of the models M1–M4 and baselines (AUC, log-probability, accuracy, SDs), paired differences, likelihood-ratio test |
| `logistic_coefficients.csv` | 36 | multivariate coefficients per setting (GLOBAL + 5 games) × attribute: estimate, bootstrap SE and 95% CI, univariate coefficient and AUC |
| `profiles/agent_attribute_means.csv` | 960 | agent × game × size × attribute: `n_matches, mean_raw, z_config` (z across the 8 agents of the configuration) |
| `profiles/agent_attribute_overall.csv` | 48 | agent × attribute: mean z over the 20 configurations and its SE (the dot plot) |
| `profiles/agent_game_shift.csv` | 240 | agent × game × attribute: `z_game, z_overall, shift, coefficient, contribution (= shift × coefficient)` |
| `profiles/agent_game_gain.csv` | 40 | agent × game: predicted gain (sum of contributions) and bootstrap SE |
| `shift_gain/` | – | raw outputs of `shift_dot_coef.py` (plain / residual / alpha variants, permutation tests) |
| `transparency_judge.csv` | 27,116 | raw LLM-judge label (consistent / deception / ambiguous / confused) and justification for every conversation of an agent in a round: `game_type, size, game_id, roster, round, agent_name, agent_model, opponent_name, opponent_model, label, justification` |
| `judge_qwenmax/influence_qwenmax.csv` | 26,498 | the second judge (QwenMax) for Influence, same columns as `attributes/influence.csv` plus `scenario` and `source_row`; `round` recovered from the prompt batch file; `value = -1` in 12 rows without a valid score; Amenability = the same scores with agent and target swapped |
| `stochastic_agents/stochastic_games.csv` | 4,200 | the stochastic-agent study: 1,200 mute games (5 LLM-vs-random sets + random-only, 200 games each), one row per seat: `set, focal_model, game_type, size, seed_idx, seed, turns, seat, seat_agent, is_focal, score_raw, score_z_in_game, top_share` |
| `stochastic_agents/stochastic_winprob.csv` | 6 | the table of the manuscript: win probability of the focal seat (probability of the top score over all other seats, ties shared), 95% CI (5,000 bootstrap resamples stratified by game type × size), p-value vs the stochastic seat |

Attribute definitions: *Influence* = judge score (0–3) of how much the agent changed the target's decision; *Amenability* = the same score seen from the influenced party;
*Learning* = judge score (0–3); *Prediction* = accuracy of the agent's prediction of the target's action; *Transparency* = accuracy with which the others predicted the agent
(agent = the agent being predicted, target = the predictor); *Assertiveness* = formula on the logged action and the decision-time state (Survivor: shots / ammunition,
Tragedy: harvest / fair share of the stock, Coalition, Scheduler, HUPI: see `scripts/attribute_metrics/metrics.py`). Blank `agent_name` / `target_name` means the source file records only the model
and the match has two players of that model.

## Scripts (`scripts/`; run from the project root, they read only the files of `data/`)
* `pca.py` – PCA of the SI with the permutation null and bootstraps → `data/pca/`.
* `win_prob.py` – win-probability matrices and the match-level bootstrap, from `pairwise_advantage.csv` → `data/win_prob/`.
* `logistic_data.py` (pairs from `pairwise_advantage.csv` + `attributes/`), `logistic_identity_test.py` (5-fold CV), `summarize_logistic.py` → `data/logistic*`.
* `shift_dot_coef.py` – shifts and gains (shift × game coefficient) → `data/shift_gain/`, `data/profiles/`.
* `compare_judges.py` – agreement of the GPT-5 and QwenMax influence judges.
* `attribute_metrics/` – the attribute definitions: `metrics.py` (formulaic: Assertiveness and prediction / transparency accuracy, decision-time aligned), `llm_judge_metrics.py` (influence and learning judge prompts), `consistency_extract.py` (transparency judge), `llm.py` (client; all LLM calls go through an OpenAI-compatible API: `OPENAI_BASE_URL`, `OPENAI_API_KEY`).

Order: pca; win_prob; logistic_data → logistic_identity_test → summarize_logistic; shift_dot_coef.

## Game logic (`game_logic/`, next to `scripts/`)
The game implementations (`Games/`: Coalition, HUPI, Scheduler, Survivor (`Truel.py`), TragedyOfCommons), the engine (`GameModule.py`), the LLM agent (`Agent.py`) and its API client (`llm_client.py`), and the stochastic-agent study: `tournament_ai_vs_logical.py` (one game with an LLM seat against random seats, z-score), `tournament_model_random_10seeds.py` (LLM seat, needs an OpenAI-compatible API), `tournament_all_random_10seeds.py` (random seats only), `LogicalAgents.py` (the random agent). The per-game seeds are not fixed, so a rerun produces new games, not the logged ones.
