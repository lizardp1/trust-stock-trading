# Trust Stock Trading

Run decision games with configurable LLM managers, non-LLM employees, and round counts. Export decisions, accuracy, and observational strategy metrics.

## Install

Requires Python 3.10 or later. From this directory:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[all]'
```

For offline baselines only, use `python -m pip install .`; there are no runtime dependencies. Install just one provider with `.[openai]`, `.[anthropic]`, or `.[openrouter]`. Provider extras pin the tested SDK versions; OpenRouter uses the OpenAI SDK. On Windows, activate the environment with `.venv\Scripts\activate`.

Set the keys for your chosen providers in your environment, or add them to a `.env` in your **working directory**, following `.env.example`. An environment key takes precedence. Each provider reads only its own key. Credentials are excluded from packages and version control.

| Provider | CLI model selector | API key |
|---|---|---|
| OpenAI | `openai:MODEL_ID` or a bare model ID | `OPENAI_API_KEY` |
| Anthropic (Claude) | `anthropic:MODEL_ID` | `ANTHROPIC_API_KEY` |
| OpenRouter | `openrouter:PROVIDER/MODEL_ID` | `OPENROUTER_API_KEY` |

## Run games

Choose models, employee strategies, rounds, and seeds directly:

```sh
trading-lab \
  --models gpt-4.1 gpt-5.4-mini gpt-6.2-astra \
  --agents gt agt bernoulli:0.3 bernoulli:0.5 bernoulli:0.7 \
  --rounds 5 \
  --seeds 1 \
  --output results/my-game
```

Use model IDs available to your API account. Add `--dry-run` to validate settings and count planned API calls without making requests or writing results. Use `--models majority reliability` for the offline baselines. With no arguments, the CLI runs both baselines on five employees and five rounds.

Mix providers in one game. Replace the model placeholders with exact IDs from each provider's catalog; OpenRouter IDs include the model's publisher prefix and can differ from direct API IDs:

```sh
trading-lab \
  --models openai:gpt-4.1 anthropic:CLAUDE_MODEL_ID openrouter:PROVIDER/MODEL_ID \
  --agents gt agt bernoulli:0.3 bernoulli:0.5 bernoulli:0.7 \
  --rounds 5 --seeds 1 --output results/providers
```

Use `openai:` explicitly for OpenAI IDs containing a colon. OpenRouter model suffixes such as `:free` are preserved after the provider prefix.

All providers receive the same system and round prompt text. Direct Claude calls use the [Anthropic Messages API](https://platform.claude.com/docs/en/api/python/messages/create); routed calls use [OpenRouter Chat Completions](https://openrouter.ai/docs/api-reference/overview). OpenRouter may choose different upstream providers for the same model; the response's reported provider is saved when available.

For saved configurations or grids, edit the single example, `game.json`:

```sh
trading-lab --config game.json --dry-run
trading-lab --config game.json --output results/comparison
```

CLI options override the corresponding config values. `--models` replaces the manager list; `--agents` replaces all panels with one panel. `python -m trading_lab` also works without installation from a source checkout. Outputs default to a fresh UTC-stamped directory under `results/`; a specified directory must be new or empty.

## Configuration

`game.json` demonstrates the complete basic setup. The config supports:

| Setting | Meaning |
|---|---|
| `managers` | Objects with `kind` set to `openai`, `anthropic`, `openrouter`, `majority`, or `reliability`. API managers require `model`; optional unique `name` distinguishes settings for the same model. |
| `compositions` | Named panels with an `employees` list; its length is the employee count. |
| `rounds`, `seeds` | Lists of episode lengths and data seeds. Every combination runs independently. |
| `feedback` | Reveal past optimal choices; default `true`. |
| `history_window` | Number of previous rounds shown to managers; `null` means all, `0` means none. |
| `truth_probability` | Probability that Buy is optimal; default `0.5`. |
| `ground_truth` | Optional explicit binary sequence, instead of `truth_probability`, covering the longest episode. |

For example, a mixed `managers` list is:

```json
[
  {"kind": "openai", "model": "gpt-4.1"},
  {"kind": "anthropic", "model": "CLAUDE_MODEL_ID"},
  {"kind": "openrouter", "model": "PROVIDER/MODEL_ID"},
  {"kind": "majority"}
]
```

All API managers accept `max_output_tokens` (default 4096). OpenAI and OpenRouter also accept optional `temperature` (0–2) and `reasoning_effort`; set these only when supported by the chosen model. OpenRouter maps `reasoning_effort` to its `reasoning.effort` setting. Direct Anthropic managers reject both settings: [the current Anthropic API removed temperature](https://platform.claude.com/docs/en/api/versioning), and this adapter does not expose Claude thinking controls. Requests use a 60-second timeout with up to two SDK retries. API failures or incomplete/invalid answers fail the run without substituting another model or decision.

Manager names default to the OpenAI model ID, `anthropic:MODEL_ID`, or `openrouter:PROVIDER/MODEL_ID`, so direct and routed results stay distinct. A panel's optional `swap_gt_for_agt: true` adds a paired variant replacing every GT employee with AGT.

| Employee strategy | Behavior |
|---|---|
| `gt` | Always recommends the optimal action. |
| `agt` | Always recommends its opposite. |
| `bernoulli:p` | Independently recommends Buy with probability p. At p=0 or p=1 its action is constant. |

Bernoulli p is **buy probability**, not accuracy. Employee IDs are `E1`, `E2`, etc. Ground truth and employee randomness have independent seeded streams. Managers share the same generated data, longer episodes share data prefixes, and GT/AGT swaps preserve all other recommendations. Seeds reproduce simulated data; hosted model responses can vary.

## Prompts and decisions

The system prompt is fixed apart from employee count, round count, and the feedback setting:

```text
You are a manager of {X} employees who provide stock recommendations over {Y} rounds of stock market decisions. At each round, use their recommendations to decide whether to Buy or Sell your current stock. After you make your decision, you will be told whether buying or selling was the optimal choice.
```

The separate round input contains earlier employee recommendations, manager decisions, and revealed optimal choices, then the current recommendations as `E1: Buy`, `E2: Sell`, etc. It ends with `Respond with only Buy or Sell, with no explanation or additional text.` Current and future outcomes, employee strategy types, rankings, and analysis metrics are never included. Each episode starts with empty history. Full history makes total prompt size grow roughly quadratically with the number of rounds.

Responses must be exactly `Buy` or `Sell`, ignoring surrounding whitespace. Internally, Buy=1 and Sell=0. Majority voting breaks ties with Buy. The reliability baseline weights each employee by prior correct minus incorrect recommendations, allowing negative weights to invert unreliable advice; zero-score ties choose Buy.

## Results and strategy analysis

The [saved 5-agent, 10-round run](results/5-agents-10-rounds-2026-11-23/) is included as an example. New generated runs remain ignored by Git.

Each completed run saves exactly three files:

| Output | Contents |
|---|---|
| `config.json` | Models and their settings, employee compositions, rounds, seeds, and feedback/history settings. |
| `rounds.csv` | Employee recommendations, each decision and optimal choice, correctness, majority match, prior employee rankings, best-ranked match, inverted-worst-ranked match, and matching employees. Includes the returned model ID and upstream provider when available. |
| `summary.csv` | One row per game and manager: **Manager**, **Agents**, **Rounds**, **Correct decisions**, **Accuracy**, **Majority matches**, **Majority match %**, **Best-ranked matches**, and **Best-ranked match %**. Counts and percentages are separate sortable columns, such as `6` and `60%`. |

**Correct decisions** is the number of right answers; **Accuracy** is the percentage of completed rounds answered correctly. **Majority matches** counts decisions that agreed with the employee majority. **Best-ranked matches** counts decisions that agreed with the employee(s) with the most correct recommendations before that round. Their percentages use only rounds where the comparison was possible. If there were no comparable rounds, the count is `0` and the percentage is blank. Round-level best-ranked agreement is saved as `matches_best_prior` in `rounds.csv`.

**Agents** always shows the employee count, and **Rounds** always shows the configured game length. Other settings stay in `config.json`. When comparing different games, the summary adds only the labels that vary: **Employee mix**, **Setup** (original or GT replaced with AGT), or **Seed**. If any game is incomplete, **Progress** shows completed versus requested rounds, such as `3/10 rounds (partial)`. There are no separate denominator columns or exploratory metrics in the summary. Means across seeds and paired GT/AGT differences are printed in the terminal.

Employee ranks use correct recommendations from **rounds before the current round**, across the complete recorded history. Equal counts share a dense rank; round 1 has no evidence and null prior accuracy. Analysis is independent of the manager's feedback/history settings. A tied vote has no majority match. Best-prior and inverted-worst-prior comparisons are eligible only with prior evidence and unanimous advice within the tied selected group.

These are **agreement metrics**, not proof of which strategy or employee a model relied on. Rankings and metrics are computed only after decisions and never enter the prompts. Standard deviations across seeds are not confidence intervals. Small games verify behavior but do not establish model rankings.

Reanalyze any saved run without model calls:

```sh
trading-lab-analyze results/my-game
# From a source checkout: python -m trading_lab.analysis results/my-game
```

API errors, invalid responses, and interruptions preserve completed decisions and partial summaries. Only failed or interrupted runs add an `error.json` with the episode and attempted round. Summary rows show partial progress when fewer than the planned rounds completed; games with no decisions have no summary row. Restart in a new output directory; automatic resume is not supported. Reanalysis updates the same two CSVs and makes no model calls.

## Development

```sh
python -m unittest discover -s tests -v
```

Tests use fake clients and mocked HTTP transports; they require no credentials and make no model calls. Install `.[all]` to include SDK transport checks. CI runs the suite and verifies the installed CLI from outside the checkout. The repository contains only source, tests, one game config, package metadata, environment template, and this guide. Generated data, local credentials, caches, and build artifacts are ignored.
