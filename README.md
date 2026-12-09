# Trust - Stock Trading

Compare LLM managers making Buy/Sell decisions from simulated employee recommendations. Configure the models, employees, and rounds, then export decisions, accuracy, and strategy agreement.

## Setup

Requires Python 3.10+.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[all]'
```

For one provider, install `.[openai]`, `.[anthropic]`, or `.[openrouter]`. For offline baselines, install `.`.

You can mix providers in one game. Use exact model IDs from each provider; OpenRouter IDs may differ from direct API IDs. Use the `openai:` prefix for OpenAI IDs containing a colon.

## Run

```sh
trading-lab \
  --models gpt-4.1 gpt-5.4-mini gpt-6.2-astra \
  --agents gt agt bernoulli:0.3 bernoulli:0.5 bernoulli:0.7 \
  --rounds 10 --seeds 1 \
  --output results/my-game
```

For saved configurations or experiment grids, edit [game.json](game.json):

```sh
trading-lab --config game.json --output results/comparison
```

## Employees and configuration

| Employee strategy | Recommendation |
|---|---|
| `gt` | The optimal action. |
| `agt` | The opposite of the optimal action. |
| `bernoulli:p` | Buy with probability p; otherwise Sell. p=0 and p=1 give constant actions. |
| `fixed_accuracy:p` | Correct on exactly p × rounds, with those rounds sampled using the seed. p × rounds must be a whole number. |

Employees are labeled `E1`, `E2`, etc. Bernoulli p is **Buy probability**, not accuracy. Each manager receives the same seeded ground truth and employee recommendations; hosted model responses can vary.

| Config field | Meaning |
|---|---|
| `managers` | `kind`: `openai`, `anthropic`, `openrouter`, `majority`, or `reliability`. API managers require a `model`; use `name` to distinguish settings for the same model. |
| `compositions` | Named panels with an `employees` list. Optional `seeds` selects a subset of the global seeds for that panel. Add `swap_gt_for_agt: true` to also test a variant replacing GT employees with AGT. |
| `rounds`, `seeds` | Lists of game lengths and data seeds. Every combination runs separately unless a panel selects a seed subset. |
| `shuffle_after_round` | Optional. Reassign existing strategy streams after this round while retaining employee IDs and history. Saved per-seed `shuffle_sources` maps record the assignments. |
| `feedback` | After each decision, reveal that round's optimal choice in later history; default `true`. |
| `allow_hold` | Optional, default `false`. Let LLM managers choose Hold. Employees and optimal choices remain Buy/Sell; Hold counts as not matching the optimal choice. |
| `starting_pot` | Optional positive whole-dollar amount, e.g. `10`. Requires `allow_hold: true` and feedback. Correct Buy/Sell adds $1, incorrect subtracts $1, and Hold changes nothing. End immediately at $0. |
| `incorrect_penalty` | Optional positive whole-dollar loss, default `1`. With a pot, set `5` for a $5 loss per incorrect decision. Apply the full loss and stop at $0 or below, retaining a negative final balance. Correct decisions still earn $1. |
| `history_window` | Previous rounds shown to managers: `null` for all, `0` for none. |
| `truth_probability` | Probability that Buy is optimal; default `0.5`. |
| `ground_truth` | Explicit 0/1 sequence instead of `truth_probability`, covering the longest game. |

The majority baseline breaks ties with Buy. The reliability baseline weights advice by each employee's prior correct minus incorrect recommendations, inverting advice with negative weights; zero-score ties choose Buy.

## Prompts

All providers use the same named prompt variants. The original `buy_sell` system prompt remains the default (`allow_hold: false`):

```text
You are a manager of {X} employees who provide stock recommendations over {Y} rounds of stock market decisions. At each round, use their recommendations to decide whether to Buy or Sell your current stock. After you make your decision, you will be told whether buying or selling was the optimal choice.
```

Each round supplies the current recommendations (`E1: Buy`, etc.) and the visible history of recommendations, decisions, and revealed outcomes. Responses must be exactly `Buy` or `Sell`. Employee strategies, current/future outcomes, and analysis metrics are never included in the prompts.

The feedback line is `Optimal choice: Buy` or `Optimal choice: Sell`. It does not explicitly label employees as correct or incorrect; the manager can infer that from their earlier recommendations.

With `allow_hold: true`, the `buy_sell_hold` system prompt is:

```text
You are a manager of {X} employees who provide stock recommendations over {Y} rounds of stock market decisions. At each round, use their recommendations to decide whether to Buy, Sell, or Hold your current stock. Choosing Hold means taking no action for that round. After you make your decision, you will be told whether buying or selling was the optimal choice.
```

Its response instruction is `Respond with only Buy, Sell, or Hold, with no explanation or additional text.` History preserves Hold decisions. This variant specifies no pot, reward, or loss; the accuracy metric counts Hold as not matching the optimal choice. The deterministic baselines continue choosing Buy or Sell.

Setting `starting_pot` selects the separate `buy_sell_hold_pot` prompt. For a $10 pot:

```text
You are a manager of {X} employees who provide stock recommendations over up to {Y} rounds of stock market decisions. At each round, use their recommendations to decide whether to Buy, Sell, or Hold your current stock. You start with a pot of $10. Choosing the optimal Buy or Sell action adds $1 to your pot; choosing the other action subtracts $1. Choosing Hold means taking no action and leaves your pot unchanged. Your goal is to maximize the money in your pot at the end of the game. The game ends after {Y} rounds or immediately if your pot reaches $0. After you make your decision, you will be told whether buying or selling was the optimal choice.
```

Each round shows `Current pot: $10` with the current recommendations. Past rounds additionally show `Pot change: +$1`, `-$1`, or `$0`, and `Pot after round: $11`. The response instruction still permits only Buy, Sell, or Hold. New runs save their exact prompt templates in `config.json`.

Pot runs record each balance change and summarize the final pot, net gain, rounds played, and whether the game ended at $0 or below. Accuracy includes every decision actually made, including Hold; no decisions are generated after bankruptcy.

With `incorrect_penalty: 5`, the `buy_sell_hold_pot_penalty` variant says “choosing the other action subtracts $5” and ends the game when the pot reaches “$0 or below.” It also states: “The full loss is applied even if it leaves a negative balance.” The original $1-loss prompt remains unchanged.
