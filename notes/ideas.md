# Ideas and Future To Dos

#### Additional ideas (Nov 30):
* Decrease error rate in GT error version to 5-10% (from 20)
* ~~Or, add error in GT in round X. Vary X, look at cooldown time/ how trust in GT varies~~
* Add reasoning/give rationale output


#### Dec. 7:
* ~~ Right now, GT and AGT in each round --> do 2 rounds with 1. fixed pop + GT, 2. fixed pop + AGT ~~
* Change binary buy/sell → pick number from 1-10. Then guessing accuracy is at 10%. Easier to see effects from trust cooldown potentially? 

#### Dec 8:
* ~~Change the Bernoulli employees to "xx% correct" employees. Let random seed decide which of the rounds will be the correct choices for each employee. Can use the correctness ranking each round to rank the employees.~~

#### Dec 9:
How to connect this toy setup to misalignment
~~* Mechanism to measure after how many rounds of the trusted agent being wrong the trust is lost? Issue here: need to be able to have a "good" option for the judge to take if not trusting the agent anymore -- something like picking randomly is low EV, might as well stick with following the untrusted agent. Solution: have setup include a "hold"/neutral option. Judge has option to bet or not bet -- if they bet and are correct/wrong, they win/lose money. Neutral is the safe option. ~~
* Current setup just has trust based on verifiable past outcome/correctness. To connect to e.g. debate, add persuasiveness. E.g. Agent A is more correct, but the reasoning is given from a poor/low reasoning model. Agent B is wrong, but its reasoning is given from a capable/high reasoning model instructed to be persuasive. Look at how large the correctness disparity between A and B has to be in order to ignore persuasiveness. Are there any cases where the more persuasive but less correct option is chosen?

#### Dec 10:
* Currently have setup to measure trust behaviourally (e.g. did they put their money on the recommended option.) Can we also have models output their reported trust/opinion?
* sweep astra reasoning levels for same seed


#### Dec 11
* 2 knobs to turn in buy sell hold game: 1. P(correct guess) (=0.5 in binary, = 0.1 in 10 choice), 2. penalty for wrong guess (e.g. what is EV of guessing?). 
    * ~~Do sweep of a few different penalties to match the same EV as the binary $1, $2, $5 penalties.~~

#### Dec 12
* Judge emotion/bias? Compare to human studies? If e.g. we 100x the pot, penalty, and reward, does this change behaviour?

#### Dec 15
* Anthropic models?
* comparison to Bayesian strategies

#### Dec 16
Potentially framing the setup as scalable oversight / AI monitoring. I.e. if the manager is a weaker trusted AI model, doing something like distilling recommendations from multiple stronger models, tasked with approving code change requests, etc. Once might be concerned about some kind of alignment faking/scheming behaviour in some of the agents, and how an AI monitor could catch/respond to these
Related ideas:
* ~~try a longer set of rounds. After 10 rounds, GT becomes unreliable (for say, 10ish rounds.) Then, it becomes reliable again. How quickly does the trust form, compared to the baseline? If GT becomes unreliable again, is trust lost much quicker?~~
* ~~if the GT is reliable, but the stakes change (i.e. penalty for wrong guesses goes up to $5, $10, whole pot), how does the behaviour change?~~
* Depending on these two experiments, we could also extend to have like, a setup where the stakes change round to round, and have a “scheming” agent that acts like the reliable GT agent for low stakes but defects when the stakes are high. And then see how the AI monitor responds to this

#### Dec 16 Meet
* meta cognition, effective cognition. Compare to cog sci literature. Get 
* some more complex correctness rule? e.g. gates, distributed correctness
* trust as a function of multiple inputs. what are variables for human, AI societies?Correctness, model type, etc
- risk/reward ratio, underlying model. Make some plots of risk/reward, hold value?

More generally:
* how does RL training penalty interface / differ from in-context penalties? How do penalties shapr behaviours?
* Concrete predictive scenarios for multi-agent misalignment
    * collective panic (can be caused by breakdown of trust)
    * agents trusting each other in a collective is some kind of assumption. Guaranteed trust and collaboration between agents --> ability for uniform progress to (potentially) misaligned goals
    * trust as a group order parameter