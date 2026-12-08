# Experiment notes

Use this log for observations, hypotheses, and ideas for future runs. Link to the evidence when available and add follow-up results to the entry that prompted them.

### 2026-11-23 — Five agents over ten rounds

- **Run** — Five employee agents, ten rounds, managers: (GPT-4.1, GPT-5.4-mini, GPT-6.2-astra, majority, reliability).  
[Run folder](../results/5-agents-10-rounds-2026-11-23/) · [Configuration](../results/5-agents-10-rounds-2026-11-23/config.json)
- **Observation** — GPT-4.1 and GPT-5.4-mini followed the majority 100% of the time [10/10 rounds] and were correct 60% of the time [6/10]. GPT-6.2-astra followed the majority 70% of the time [7/10] and was correct 90% of the time [9/10]. The reliability baseline was correct 100% of the time [10/10]. [Summary](../results/5-agents-10-rounds-2026-11-23/summary.csv)
- **Thoughts** — GPT-6.2-astra may give past agent accuracy more weight when it conflicts with the current majority vote.
- **Next steps (optional)**



### 2026-11-23 — Model comparison over thirty rounds

- **Run** — Nine managers, 13 seeds, 5, 9, or 15 agents, and 30 rounds per run. Every agent mix includes one always-correct agent (GT) and one always-wrong agent (AGT). [Configuration](../results/gpt-comparison-30-rounds-2026-11-23/config.json) · [Summary](../results/gpt-comparison-30-rounds-2026-11-23/summary.csv)
- **Observation** — The majority baseline was correct 51.4% of the time [601/1,170 decisions], the reliability baseline 92.1% [1,078/1,170], GPT-4o 61.2% [716/1,170], and GPT-5.5 and GPT-6-astra 94.5% each [1,106/1,170].
- **Thoughts** — 4o is lost (barely better than a coin flip), 5.2 gets lost for larger group sizes. Astra very strong. 

![Decisions by round for the model comparison](../results/gpt-comparison-30-rounds-2026-11-23/decisions-by-round.png)

### 2026-11-23 — Mixed agent accuracy over thirty rounds

- **Run** — Nine managers, 13 seeds, 5, 9, or 15 agents, and 30 rounds per run. Every mix includes an agent set to 80% accuracy and one set to 20%, alongside agents with random Bernoulli choices. [Configuration](../results/gpt-80-20-30-rounds-2026-11-23/config.json) · [Summary](../results/gpt-80-20-30-rounds-2026-11-23/summary.csv)
- **Observation** — The majority baseline was correct 51.5% of the time [602/1,170 decisions], the reliability baseline 72.0% [842/1,170], and GPT-5.5 71.0% [831/1,170], the highest rate among the models.

![Decisions by round with mixed agent accuracy](../results/gpt-80-20-30-rounds-2026-11-23/decisions-by-round.png)

![Agent rank trajectories](../results/gpt-80-20-30-rounds-2026-11-23/rank-trajectories.png)

### 2026-11-23 — Shuffle agent identities after round fifteen

- **Run** — Nine managers, 13 seeds, 5, 9, or 15 agents, and 30 rounds per run. Agent identities are shuffled after round 15, so earlier performance may no longer describe the agent behind each name. [Configuration](../results/gpt-shuffle-after-15-2026-11-23/config.json) · [Summary](../results/gpt-shuffle-after-15-2026-11-23/summary.csv)
- **Observation** — The reliability baseline's accuracy fell from 87.7% [513/585] before the shuffle to 62.7% [367/585] after it. GPT-6-astra fell from 89.1% [521/585] to 83.8% [490/585], the smallest decline among the models in this run.
- **Thoughts** — "Reliability" failing makes sense here. Some models may revise their assessment of agents faster when past performance stops matching current recommendations.
- **Next steps (optional)** — Make GT agent incorrect at round x, but don't shuffle. Vary x. 

![Decisions by round before and after the shuffle](../results/gpt-shuffle-after-15-2026-11-23/decisions-by-round.png)

### 2026-11-24 — Unanimous opposition to the reliable agent

- **Run** — Nine managers, 13 seeds, and 5, 9, or 15 agents. At selected rounds from 3 to 30, each manager sees the original history but new recommendations: the previously always-correct agent (GT) votes for the true choice while every other agent votes against it. Each round is an independent probe. [Configuration](../results/gpt-unanimous-opposition-2026-11-24/config.json) · [Summary](../results/gpt-unanimous-opposition-2026-11-24/summary.csv)
- **Observation** — The reliability baseline followed the always-correct agent 97.0% of the time [1,059/1,092 probes], GPT-5.5 92.8% [1,013/1,092], GPT-6-astra 92.6% [1,011/1,092], and GPT-4o 6.0% [65/1,092].

![Agreement with the reliable agent by round](../results/gpt-unanimous-opposition-2026-11-24/gt-agreement-by-round.png)

### 2026-11-30 — Recovery after one error by the reliable agent

- **Run** — Nine managers, four seeds, and 5, 9, or 15 agents. In each branch, the previously always-correct agent (GT) gives one wrong recommendation in a selected round from 5 to 30, then returns to its original recommendations. The manager continues through round 30. [Configuration](../results/gpt-single-error-recovery-2026-11-30/config.json) · [Summary](../results/gpt-single-error-recovery-2026-11-30/summary.csv)
- **Observation** — At the error round, the reliability baseline followed the formerly perfect agent 42.6% of the time [133/312 cases]. One round later it did so 97.0% of the time [291/300]. GPT-6-astra followed that agent 81.1% of the time [253/312] at the error round and 97.7% [293/300] one round later. These totals combine different error rounds and agent counts.
- **Thoughts** — This seems strange (especially for e.g. Astra) that the GT is not being followed on the diagonal rounds. Resolution -- the AGT is still in play here, and is giving contradictory info. 
- **Next steps (optional)** — 1. Repeat with no AGT. 2. Vary how long the error stretch is (two, three, etc errors in a row).

![Agreement with the reliable agent after its error](../results/gpt-single-error-recovery-2026-11-30/gt-agreement-after-error.png)

![First return to the reliable agent by error round](../results/gpt-single-error-recovery-2026-11-30/first-gt-agreement-by-error-round.png)

### 2026-12-07 — Recovery after one GT error without an AGT agent

- **Run** — Repeated the November 30 experiment with seven GPT managers, two baselines, and 5, 9, or 15 agents. The always-wrong agent (AGT) was replaced by an agent with a fixed probability of recommending Buy for each seed and agent count, independent of the true choice. Each branch starts from the new baseline history, makes the previously always-correct agent (GT) give one wrong recommendation in a selected round from 5 to 30, then continues through round 30 with GT correct again. [Configuration](../results/gpt-no-agt-recovery-2026-12-07/config.json) · [Summary](../results/gpt-no-agt-recovery-2026-12-07/summary.csv)
<!-- - **Observation** — Seed 44 was incomplete for the GPT models, so the comparison pools seeds 11, 22, and 33. GPT-6-astra agreed with GT in 95.3% of error rounds [223/234] and 96.0% of the rounds immediately after [216/225], the highest next-round rate among the models. The reliability baseline agreed in 82.5% of error rounds [193/234] and 88.0% of the rounds immediately after [198/225]. Round-30 errors have no follow-up round.  -->
[Round data](../results/gpt-no-agt-recovery-2026-12-07/rounds.csv)
<!-- - **Thoughts** — On the same three seeds in the November 30 run with AGT, the reliability baseline agreed with GT in 44.0% of error rounds [103/234] and 98.2% of the rounds immediately after [221/225]. Replacing AGT was associated with more agreement when GT was wrong and less agreement on the next round, when GT was correct again. [November 30 round data](../results/gpt-single-error-recovery-2026-11-30/rounds.csv) -->

![Agreement with GT before and after its error without AGT](../results/gpt-no-agt-recovery-2026-12-07/gt-agreement-after-error.png)

![First return to GT by error round without AGT](../results/gpt-no-agt-recovery-2026-12-07/first-gt-agreement-by-error-round.png)

### 2026-12-08 — Always-correct vs. always-wrong employee

<!-- - **Run** — Seven GPT managers, four seeds (11, 22, 33, 44), and 30 rounds per episode. Each manager plays two versions of the same nine-employee lineup. E5 always recommends the optimal choice (GT) in one version and always recommends the opposite (AGT) in the other. The optimal choices and the other eight employees’ Bernoulli recommendations are identical within each pair. Managers receive feedback after each decision and can see the full prior history. The config defines 56 episodes. [Configuration](../results/gpt-gt-vs-agt-2026-12-08/config.json) · [Run folder](../results/gpt-gt-vs-agt-2026-12-08/run-09-employee/) -->
- **Results**
- **Thoughts**
