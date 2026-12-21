# Claude replication of four GPT decision games

Each model plays the same 13 seeds with 5, 9 and 15 employees. Each game starts with $10 and lasts up to 30 rounds. A correct pick earns $1 and Hold leaves the balance unchanged. A wrong pick costs the full penalty even when the balance goes below zero. A balance of zero or less ends the game.

| Condition | Choices | Loss on a wrong pick | Mean change for a random pick | Archived GPT run |
| --- | --- | ---: | ---: | --- |
| A | Buy, Sell, Hold | $2 | −$0.500 | [Trading, lower penalty](../buy_sell_hold/gpt-pot-10-loss-2-no-agt-all-50-percent-after-15-2026-12-10) |
| B | Buy, Sell, Hold | $5 | −$2.000 | [Trading, higher penalty](../buy_sell_hold/gpt-pot-10-loss-5-no-agt-all-50-percent-after-15-2026-12-10) |
| C | 1–10, Hold | $0.67 | −$0.503 | [Numbers, lower penalty](../number_choice/astra-gt-to-uniform-loss-0.67-2026-12-11/run) |
| D | 1–10, Hold | $2.33 | −$1.997 | [Numbers, higher penalty](../number_choice/astra-gt-to-uniform-loss-2.33-2026-12-11/run) |

The archived GPT runs supply the system text, round prompts, employee recommendations and correct answers. Every Claude game has its own history of choices and balances. In rounds 1–15 one employee is always correct. From round 16 everyone guesses at random, with no announcement to the manager. In A and B the other employees have different accuracy targets before the switch. In C and D those employees guess uniformly throughout. That difference limits what a comparison between formats can tell us about the number of choices alone.

## Reading the results

- [Comparison](comparison.png) and [underlying values](comparison.csv) include the saved GPT-6 Astra games as a common reference. The outcome columns use games that ended at round 30 or in bankruptcy. Each model and condition has 39 planned games. Check the finished count before comparing models. Selective interruptions can bias the averages.
- The four round-by-round charts use the same finished games for the lines and strategy bars. They exclude interrupted games from the first round onward. Accuracy counts Hold as incorrect and excludes rounds after bankruptcy. The mean balance carries bankrupt games forward at their final balance. The best matching rank uses prior employee accuracy within the current phase. A match is evidence of agreement, which can occur by chance.
- Each strategy bar shows the distribution across finished games in that panel. When fewer than 13 games finished, the label gives the count. Games appear as bankrupt after their last decision. At a given round, a match with the initially perfect employee takes priority over another top-ranked employee or the most popular choice.
- Hold rates pool actual decisions within a phase. The initial Hold streak ends at the first pick or round 15. The second streak counts consecutive picks starting in round 16 until a Hold or the end of the game, among finished games that reached round 16. The count of games with no later Hold includes games that went bankrupt before a Hold could occur.
- [Rounds](rounds.csv) records valid decisions. [Game summaries](summary.csv) and [interruptions](interruptions.csv) distinguish bankruptcy, a provider refusal and failure to return a valid choice. An interrupted game has no final balance. The interruption round is the first round with no decision.

## Model requests and reproducibility

The [runner](../../trading_lab/claude_replication.py) calls Anthropic directly with low effort, a 2,048-token output limit and five-minute caching of completed history. A truncated response raises the retry limit to 8,192 tokens. The first 9-employee seed served as the pilot and its decisions are included once. The [manifest](config.json) records model IDs, exact prompts, file hashes and prices. Model responses can vary even with identical seeded inputs.

Only an allowed label with optional surrounding whitespace counts as a decision. A refusal stops the game immediately. A malformed or truncated response gets up to two retries on the same prompt. After three unsuccessful responses the game stops. The local journal keeps usage and stop reasons without retaining unparsed responses. An invalid response alone cannot identify why the model failed to give a choice.

The [cost estimate](usage.csv) covers the seven Claude models shown here. It uses reported input, output, cache write and cache read tokens, including unsuccessful responses, at [Anthropic's standard rates](https://platform.claude.com/docs/en/about-claude/pricing). The private billing journal retains all historical charges, including those outside the current comparison.

Run these commands from the repository root to check the archived inputs, audit the decisions and regenerate the comparison without model calls.

```sh
python3 -m trading_lab.claude_replication --dry-run
python3 results/claude-replication-2026-12-21/verify.py
python3 results/claude-replication-2026-12-21/plot.py
```

The full audit checks each planned game against the original independent sources, including the balances and every round before an interruption. The live runner uses a local journal under the ignored runtime directory to resume unfinished games. It skips completed and interrupted games.
