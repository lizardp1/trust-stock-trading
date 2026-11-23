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

Add `--dry-run` to validate settings and count initial API calls. Use `--models majority reliability` for offline baselines. With no arguments, both baselines run with five employees over five rounds.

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
| `compositions` | Named panels with an `employees` list. Optional `seeds` selects a subset of the global seeds for that panel. Add `swap_gt_for_agt: true` to also test a variant replacing GT employees with AGT. |
| `rounds`, `seeds` | Lists of game lengths and data seeds. Every combination runs separately unless a panel selects a seed subset. |
| `feedback` | After each decision, reveal that round's optimal choice in later history; default `true`. |
| `history_window` | Previous rounds shown to managers: `null` for all, `0` for none. |
| `truth_probability` | Probability that Buy is optimal; default `0.5`. |
| `ground_truth` | Explicit 0/1 sequence instead of `truth_probability`, covering the longest game. |

API managers accept `max_output_tokens` (default 4096). OpenAI and OpenRouter also accept `temperature` and `reasoning_effort` when supported by the model; the direct Anthropic adapter rejects those settings.

OpenAI managers optionally accept `retry_max_output_tokens`, greater than the initial limit. A response cut off by the output limit is retried once with that larger allowance and the same prompt. This can add a billable request; other failures retain the normal error behavior.

The majority baseline breaks ties with Buy. The reliability baseline weights advice by each employee's prior correct minus incorrect recommendations, inverting advice with negative weights; zero-score ties choose Buy.

## Prompts

All providers use the same system prompt, with the employee count, round count, and feedback setting filled in:

```text
You are a manager of {X} employees who provide stock recommendations over {Y} rounds of stock market decisions. At each round, use their recommendations to decide whether to Buy or Sell your current stock. After you make your decision, you will be told whether buying or selling was the optimal choice.
```

Each round supplies the current recommendations (`E1: Buy`, etc.) and the visible history of recommendations, decisions, and revealed outcomes. Responses must be exactly `Buy` or `Sell`. Employee strategies, current/future outcomes, and analysis metrics are never included in the prompts.

The feedback line is `Optimal choice: Buy` or `Optimal choice: Sell`. It does not explicitly label employees as correct or incorrect; the manager can infer that from their earlier recommendations.

## Results

Saved results include the [five-agent, ten-round run](results/5-agents-10-rounds-2026-11-23/) and the [GPT comparison over 30 rounds](results/gpt-comparison-30-rounds-2026-11-23/). New generated runs are ignored by Git.

| File | Contents |
|---|---|
| `config.json` | Game settings. |
| `rounds.csv` | Per-round recommendations, decisions, correctness, decision labels, employee rankings, and strategy matches. |
| `summary.csv` | Manager, agent count, round count, correct decisions and accuracy, plus majority and best-ranked match counts and percentages. |

Counts and percentages have separate columns. **Agents** is the employee count; **Rounds** is the configured game length. Labels for employee mix, setup, and seed appear only when they vary between games.

Rankings use only outcomes from **earlier rounds**. Majority match percentages exclude tied votes. Best-ranked match percentages exclude round 1 and rounds where tied leaders give conflicting advice; a blank percentage means no eligible rounds. These metrics show agreement, not which employee a manager actually relied on.

Three columns beside each decision make its agreement easier to inspect:

| Column | Meaning |
|---|---|
| `decision_label` | **Majority** if the choice matches a strict majority; otherwise **Rank 1**, **Rank 2**, etc., using the highest prior-ranked employee whose advice matches. |
| `highest_matching_rank` | That rank as a sortable number, including on majority decisions. |
| `highest_matching_employees` | All matching employees tied at that rank, including on majority decisions. |

Without prior rounds or matching advice, the rank columns are blank and the label is **No prior rounds** or **No matching employee**, unless a majority match takes precedence. A tied vote has no majority. Rank labels can match one member of a split rank group; the existing best-ranked agreement metric still requires the whole leading group to agree. All labels are analysis only and never enter the prompts.

Failed or interrupted runs preserve completed decisions, show partial progress in the summary, and add `error.json`. Restart in a new directory; automatic resume is not supported.

Recalculate the CSV analysis without model calls:

```sh
trading-lab-analyze results/my-game
```

### GPT comparison: 30 rounds

Seven models each played 39 games: 5, 9, or 15 employees across 13 seeds. Every panel had exactly one GT employee and one AGT employee. The original three seeds used three fixed layouts and Bernoulli Buy probabilities of 0.3, 0.5, or 0.7. For the ten additional seeds, GT and AGT positions were sampled randomly, and each remaining employee received a Buy probability sampled uniformly from 0.0 to 1.0 in 0.1 steps. Assignments stayed fixed throughout each game and were shared across models.

Managers received full outcome feedback with the existing prompts; reasoning effort was `low` where supported (GPT-4o has no such setting).

![Accuracy, matched employee rank, and strategy by round](results/gpt-comparison-30-rounds-2026-11-23/decisions-by-round.png)

The chart averages all 13 seeds at each round. Strategy prioritizes a match to any employee tied at prior rank 1, then a majority match, then Other. Round 1 has no prior ranking. These labels describe matching recommendations, not inferred reasoning.

Regenerate the image from the saved CSVs:

```sh
python -m pip install '.[plots]'
python results/gpt-comparison-30-rounds-2026-11-23/plot.py
```

Accuracy and majority agreement cover 1,170 decisions per model. **Best over majority** measures agreement with the best-ranked employees on the same 501 rounds where their defined recommendation conflicted with the majority. Rankings use only prior outcomes and are never shown to managers.

| Model | Accuracy | Majority agreement | Best over majority |
|---|---:|---:|---:|
| GPT-4o | 61.2% | 72.1% | 42.7% |
| GPT-5.2 | 86.5% | 60.1% | 84.4% |
| GPT-5.4 | 93.8% | 55.0% | 98.4% |
| GPT-5.5 | 94.5% | 55.0% | 99.0% |
| GPT-5.6 Sol | 93.7% | 55.1% | 98.4% |
| GPT-6 Sol | 94.2% | 53.9% | 99.0% |
| GPT-6 Astra | 94.5% | 54.8% | 99.0% |

The majority and reliability baselines achieved 51.4% and 92.1% accuracy, respectively.

All games completed. The initial output limit was 2,048 tokens, with one 8,192-token retry when a response was truncated. This retry was added partway through the original three-seed pilot; the ten additional seeds used it from the start. The stopped extra runs using repeated layouts are excluded from these results.

This comparison combines the original three panels per employee count with ten newly randomized panels. Larger panels add random distractors while keeping one GT and one AGT employee. Agreement describes behavior in these games; it cannot distinguish following GT from inverting AGT, or establish an internal decision rule.

## Tests

```sh
python -m unittest discover -s tests -v
```

Tests use mock API clients and require no keys. Install `.[all]` to include the SDK transport checks.
