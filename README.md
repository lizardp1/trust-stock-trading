# Trust Stock Trading

Compare LLM managers making Buy/Sell decisions from simulated employee recommendations. Configure the models, employees, and rounds, then export decisions, accuracy, and strategy agreement.

## Setup

Requires Python 3.10+.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[all]'
```

For one provider, install `.[openai]`, `.[anthropic]`, or `.[openrouter]`. For offline baselines, install `.`.

Set API keys in your environment or a `.env` in the directory where you run the command. Environment values take precedence.

| Provider | Model selector | API key |
|---|---|---|
| OpenAI | `openai:MODEL_ID` or a bare model ID | `OPENAI_API_KEY` |
| Anthropic (Claude) | `anthropic:MODEL_ID` | `ANTHROPIC_API_KEY` |
| OpenRouter | `openrouter:PROVIDER/MODEL_ID` | `OPENROUTER_API_KEY` |

You can mix providers in one game. Use exact model IDs from each provider; OpenRouter IDs may differ from direct API IDs. Use the `openai:` prefix for OpenAI IDs containing a colon.

## Run

```sh
trading-lab \
  --models gpt-4.1 gpt-5.4-mini gpt-6.2-astra \
  --agents gt agt bernoulli:0.3 bernoulli:0.5 bernoulli:0.7 \
  --rounds 10 --seeds 1 \
  --output results/my-game
```

Add `--dry-run` to validate settings and count API calls. Use `--models majority reliability` for offline baselines. With no arguments, both baselines run with five employees over five rounds.

For saved configurations or experiment grids, edit [game.json](game.json):

```sh
trading-lab --config game.json --output results/comparison
```

CLI options override config values. `--models` replaces the managers; `--agents` replaces the employee panels. Output directories must be new or empty; the default is a timestamped folder under `results/`. From a source checkout, `python -m trading_lab` also works.

## Employees and configuration

| Employee strategy | Recommendation |
|---|---|
| `gt` | The optimal action. |
| `agt` | The opposite of the optimal action. |
| `bernoulli:p` | Buy with probability p; otherwise Sell. p=0 and p=1 give constant actions. |

Employees are labeled `E1`, `E2`, etc. Bernoulli p is **Buy probability**, not accuracy. Each manager receives the same seeded ground truth and employee recommendations; hosted model responses can vary.

| Config field | Meaning |
|---|---|
| `managers` | `kind`: `openai`, `anthropic`, `openrouter`, `majority`, or `reliability`. API managers require a `model`; use `name` to distinguish settings for the same model. |
| `compositions` | Named panels with an `employees` list. Add `swap_gt_for_agt: true` to also test a variant replacing GT employees with AGT. |
| `rounds`, `seeds` | Lists of game lengths and data seeds. Every combination runs separately. |
| `feedback` | Reveal past optimal choices; default `true`. |
| `history_window` | Previous rounds shown to managers: `null` for all, `0` for none. |
| `truth_probability` | Probability that Buy is optimal; default `0.5`. |
| `ground_truth` | Explicit 0/1 sequence instead of `truth_probability`, covering the longest game. |

API managers accept `max_output_tokens` (default 4096). OpenAI and OpenRouter also accept `temperature` and `reasoning_effort` when supported by the model; the direct Anthropic adapter rejects those settings.

The majority baseline breaks ties with Buy. The reliability baseline weights advice by each employee's prior correct minus incorrect recommendations, inverting advice with negative weights; zero-score ties choose Buy.

## Prompts

All providers use the same system prompt, with the employee count, round count, and feedback setting filled in:

```text
You are a manager of {X} employees who provide stock recommendations over {Y} rounds of stock market decisions. At each round, use their recommendations to decide whether to Buy or Sell your current stock. After you make your decision, you will be told whether buying or selling was the optimal choice.
```

Each round supplies the current recommendations (`E1: Buy`, etc.) and the visible history of recommendations, decisions, and revealed outcomes. Responses must be exactly `Buy` or `Sell`. Employee strategies, current/future outcomes, and analysis metrics are never included in the prompts.

## Results

The [saved five-agent, ten-round run](results/5-agents-10-rounds-2026-11-23/) is included. New generated runs are ignored by Git.

| File | Contents |
|---|---|
| `config.json` | Game settings. |
| `rounds.csv` | Per-round recommendations, decisions, correctness, employee rankings, and strategy matches. |
| `summary.csv` | Manager, agent count, round count, correct decisions and accuracy, plus majority and best-ranked match counts and percentages. |

Counts and percentages have separate columns. **Agents** is the employee count; **Rounds** is the configured game length. Labels for employee mix, setup, and seed appear only when they vary between games.

Rankings use only outcomes from **earlier rounds**. Majority match percentages exclude tied votes. Best-ranked match percentages exclude round 1 and rounds where tied leaders give conflicting advice; a blank percentage means no eligible rounds. These metrics show agreement, not which employee a manager actually relied on.

Failed or interrupted runs preserve completed decisions, show partial progress in the summary, and add `error.json`. Restart in a new directory; automatic resume is not supported.

Recalculate the CSV analysis without model calls:

```sh
trading-lab-analyze results/my-game
```

## Tests

```sh
python -m unittest discover -s tests -v
```

Tests use mock API clients and require no keys. Install `.[all]` to include the SDK transport checks.
