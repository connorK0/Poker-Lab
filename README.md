# Poker opponent modeling & exploitation (offline research)

A research framework for answering one question rigorously: **how many hands of play does it
take to recognize what kind of player someone is, and how much does that help predict what they
will do next?** And once you know, **how much can you win by exploiting it, and at what risk?**

* **Phase 1** answers the first question for synthetic opponents. Simulated no-limit hold'em
  bots with known ground truth are profiled from hand histories alone.
* **Phase 2** builds the game-theoretic baseline and answers the second question exactly in
  small games. It solves Kuhn and Leduc poker with CFR variants, Deep CFR and an LP. It then
  models Leduc bots from what a player can see and exploits them with best, restricted Nash
  and data-biased responses, then tests that against bots the model cannot describe or that
  adapt.
* **Phase 3** carries both questions to hold'em, starting with heads-up push/fold. It solves
  that game exactly, models push/fold opponents and ranks exploits with posterior intervals and
  model-fit checks, and imports real hand histories in the PHH format. It then tests the
  bot-trained models on the professionals of the Pluribus hands, and the exploits against
  opponents that adapt to them.

Every claim is measured on held-out players across independent seeds with confidence
intervals. The repository also contains the typed skeleton that Phases 4–5 (home-game
capture, live evaluation) plug into.

> **Scope.** Offline research only: no integration with any online poker site, no scraping or
> screen reading, and no real-time assistance for real-money online play. Advice-producing code
> sits behind an information firewall enforced in code (see [Information firewall](#information-firewall)).

**New here?** [`docs/BUILD_LOG.md`](docs/BUILD_LOG.md) explains how every step was built (the
poker, the statistics, the ML and the engineering) in enough detail to rebuild the project.

## Results explorer

[`experiments/results/explorer.html`](experiments/results/explorer.html) is an interactive page
covering every result below and more. Pick a phase, then a section. The buttons above the charts
switch the model, game, sample size, opponent model, response type and bot archetype. It is one
self-contained file: download it and open it in any browser, offline.

* Every chart has a hover readout and a legend that hides or shows series.
* Every chart has a table view with the exact numbers.
* Light and dark themes are supported.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/explorer-dark.png">
  <img alt="The results explorer: Phase 2 exploitation page, with controls for metric, opponent model and bot archetype above two line charts of gain and losses vs hands observed" src="docs/img/explorer.png">
</picture>

```bash
python -m experiments.explorer                 # rebuild it (the phase runners do this after full runs)
python -m experiments.explorer.browser_check   # optional: click through every view in headless Chrome/Edge
```

Each phase adds sections as its experiments produce numbers. `tests/test_explorer.py` fails if
a results file has no section or if the committed page is out of date.

## Phase 1 results

**Setup.** Five independent replicates (seeds). Each draws 300 training and 150 held-out bots
evenly from five archetypes (nit, TAG, LAG, calling station, maniac), simulates 2,000 hands per
bot (150k hands per seed), and refits everything. Training and test bots play in *separate*
leagues, so held-out players never sat at a table with training players. Brackets are 95%
t-intervals across seeds. Reproduce with `python -m experiments.run_phase1 --seed 2026`. These
results were first produced at commit `98c6dab` and reproduced exactly at `348c4d5`
(simulation fingerprint `dbec7cdce9d0`). All numbers per
seed are in `experiments/results/phase1/phase1_results.json`, and the full tables are in
[`phase1_summary.md`](experiments/results/phase1/phase1_summary.md). Analyses marked
*post hoc* were added after seeing a first run; everything else was fixed beforehand.

### 1. How many hands to identify a player's type (the headline)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="experiments/results/phase1/hands_to_identify-dark.png">
  <img alt="Accuracy and log-loss vs hands observed for three classifiers, with oracle and chance reference lines" src="experiments/results/phase1/hands_to_identify.png">
</picture>

| Hands observed | 25 | 50 | 100 | 200 | 500 | 1,000 | 2,000 |
|---|---|---|---|---|---|---|---|
| Accuracy, logistic on shrunk stats (primary) | 73.9% [72.5, 75.2] | 81.4% [80.0, 82.7] | 86.4% [84.1, 88.7] | 90.1% [89.0, 91.2] | 93.5% [92.2, 94.8] | 94.8% [93.5, 96.1] | 95.7% [95.0, 96.5] |
| Accuracy without bet-sizing features (post hoc) | 70.5% | 77.6% | 82.9% | 87.8% | 91.8% | 94.6% | 95.5% |
| Log-loss, primary (chance 1.61) | 0.58 | 0.43 | 0.32 | 0.25 | 0.19 | 0.16 | 0.15 |

* **80% accuracy after ~44 hands** (40–49 across seeds), **90% after ~194** (150–264),
  **95% after ~934** (reached in 4 of 5 seeds within 2,000 hands). With infinitely many hands
  the ceiling is 99.2% (a classifier on the true parameters), since neighboring archetypes
  overlap by design.
* **Leakage control:** retraining with labels shuffled across training players scores 19.5%
  [13.2, 25.8], i.e. chance.
* **Bet sizing is a crutch at small samples.** Bots size bets by type with little noise.
  Without sizing features, 80% takes ~68 hands and 90% ~334 (about 1.5–1.7x more). The gap
  vanishes beyond ~500 hands.
* **Simple beat complex.** Boosted trees were never better than logistic regression and had
  worse log-loss at every size (90% at ~433 hands).
* **Home-game feasibility.** At a live pace of roughly 25–35 hands an hour, 80% identification
  of a *bot* takes about 1.5–2 hours of play against it and 90% a full session. People will
  take longer (no reliable sizing tells, changing play). Profiles therefore have to accumulate
  across sessions, which `ProfileStore` does.

### 2. Calibration

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="experiments/results/phase1/calibration-dark.png">
  <img alt="Reliability diagrams at 50, 200 and 1000 hands and expected calibration error vs hands" src="experiments/results/phase1/calibration.png">
</picture>

The logistic model needs no global correction (fitted temperature 0.99 [0.92, 1.06]). Its
miscalibration depends on sample size, though: overconfident at 25 hands, underconfident from
200 hands up (reliability curves above the diagonal). A temperature per sample size (*post
hoc*; fitted from 1.24 at 25 hands down to 0.55 at 2,000) cuts expected calibration error at
200+ hands from 0.031–0.057 to 0.015–0.025. Boosted trees are overconfident (T = 1.50); scaling
cuts their ECE from 0.079 to 0.030 at 25 hands.

### 3. Shrinkage ablation: empirical-Bayes vs raw stats

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="experiments/results/phase1/shrinkage_ablation-dark.png">
  <img alt="Accuracy and log-loss differences between shrunk and raw features vs hands observed" src="experiments/results/phase1/shrinkage_ablation.png">
</picture>

Shrinkage clearly helps the **linear** model. Log-loss is lower at every sample size (−0.066
at 25 hands, −0.143 at 2,000), and accuracy is 2–5 points higher from 200 hands up. For
**boosted trees** the effect is indistinguishable from zero almost everywhere. The prediction
that shrinkage matters "especially at small samples" held only for log-loss at 25 hands. For
the linear model the benefit *grows* with hands. Our hypothesis (untested) is that
rare-opportunity stats stay noisy even at 2,000 hands and raw rates of exactly 0 or 1 become
extreme logits, which trees ignore and linear models do not.

### 4. Which archetypes get confused, and until when

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="experiments/results/phase1/confusion-dark.png">
  <img alt="Row-normalized confusion matrices at 25, 100, 500 and 2000 hands" src="experiments/results/phase1/confusion.png">
</picture>

Errors are between neighbors on the tight-loose axis: nit–TAG, TAG–LAG, LAG–maniac.
Calling stations are recognized 98% of the time after 25 hands. At 2,000 hands the remaining
errors are nit→TAG (8%) and LAG→TAG (6%), where the archetype distributions genuinely overlap.
Per-archetype recall is in [`per_class_recall.png`](experiments/results/phase1/per_class_recall.png).

### 5. Recovering the continuous tendencies (a weak result)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="experiments/results/phase1/param_regression-dark.png">
  <img alt="Within-archetype R squared per parameter and mean R squared vs hands for three methods" src="experiments/results/phase1/param_regression.png">
</picture>

Against the population mean, regression looks strong (mean out-of-sample R² 0.78 at 25
hands, 0.92 at 2,000). But most of that is *which archetype* a bot belongs to. Measured
**within archetype** (*post hoc*: the baseline is knowing the true type), mean R² is −0.86 at
25 hands, −0.13 at 100, +0.21 at 500 and only +0.35 at 2,000. Range width (0.90) and bet size
(0.97) are recovered individually. Fold-to-aggression (0.14), value aggression (0.15) and
**bluff frequency (−0.15)** are not, even after 2,000 hands. Those are the tendencies an
exploit would care about most, which tempers the classification result.

### 6. Predicting a player's next action (the metric Phase 5 reuses)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="experiments/results/phase1/action_prediction-dark.png">
  <img alt="Next-action log-loss for population, profile and oracle models vs hands observed" src="experiments/results/phase1/action_prediction.png">
</picture>

| Hands observed before the 100-hand window | 0 | 25 | 100 | 500 | 1,500 |
|---|---|---|---|---|---|
| Log-loss, population baseline (situation only) | 0.773 | 0.774 | 0.771 | 0.771 | 0.771 |
| Log-loss, situation + profile | 0.771 | 0.688 | 0.678 | 0.672 | 0.674 |
| Reduction vs population | 0.3% [0.2, 0.4] | 11.2% [10.8, 11.6] | 12.0% [11.3, 12.8] | 12.8% [12.2, 13.3] | 12.6% [12.0, 13.3] |
| Share of the gap to the true-parameter oracle closed | 2% | 81% | 90% | 94.5% | 94% |

Fold / check-call / bet-raise is predicted for every decision of held-out players, from a
profile built only on *earlier* hands. 25 hands of history already cut log-loss by 11% and
close 81% of the gap to an oracle that knows the bot's true parameters. From 100 hands on, the
profile model beats an oracle that knows only the true archetype (0.678 vs 0.682). With zero
hands the profile carries no information, yet the model is 0.3% better than the baseline. This
is a modelling artifact (two separately fitted models), small next to the gains but reported.

### 7. Do the bots play like their archetypes? (M3 sanity check)

300 bots × 3,000 hands, measured against HUD ranges written *before* any simulation (in
parentheses). 29 of 30 cells land in range and all 4 intended orderings hold. The one miss is
marked ✗.

| Archetype | VPIP % | PFR % | 3-bet % | AF | C-bet % | Fold to c-bet % | WTSD % | W$SD % |
|---|---|---|---|---|---|---|---|---|
| Nit | 10.9 (8–16) | 6.8 (6–13) | 2.3 (1.5–5) | 2.34 (1.5–3.5) | 56.8 (45–65) | 54.0 (55–80) ✗ | 44.3 | 59.9 |
| TAG | 19.8 (17–26) | 14.4 (13–22) | 5.4 (4–9) | 2.97 (2–4) | 70.1 (60–78) | 49.4 (40–60) | 43.5 | 54.9 |
| LAG | 29.4 (26–38) | 21.8 (20–32) | 12.5 (7–14) | 3.51 (2.5–5) | 79.2 (68–85) | 41.1 (30–50) | 47.2 | 50.2 |
| Station | 44.1 (35–60) | 5.7 (3–12) | 2.6 (0.5–4) | 0.33 (0.3–1.2) | 29.3 (20–45) | 19.0 (5–25) | 70.0 | 47.4 |
| Maniac | 54.6 (45–75) | 38.8 (32–60) | 27.9 (12–30) | 3.62 (3–8) | 85.8 (75–95) | 33.1 (10–35) | 51.0 | 41.8 |

Each parameter moves the stat it is meant to (Spearman ρ across bots: range width→VPIP 0.99,
c-bet frequency→c-bet 0.97, fold-to-aggression→fold to bet 0.96, bluff frequency→aggression
0.68). Figure: [`bot_sanity_stats.png`](experiments/results/phase1/bot_sanity/bot_sanity_stats.png).
WTSD is far above typical human values, a known realism gap (see Limitations).

## Phase 2 results: equilibrium baselines and exploitation in small games

Phase 2 works on Kuhn poker (12 information sets) and Leduc hold'em (936). Both are small enough
that every strategy is evaluated **exactly**: exploitability comes from a full best response, never
from sampled play. Exploitability is NashConv / 2 in chips per hand (OpenSpiel's convention), so 0
means an exact equilibrium and the uniform random policy scores 0.46 in Kuhn and 2.37 in Leduc.
Reproduce with `python -m experiments.run_phase2 --seed 2026` (~3 h on 16 logical
processors, the sum of the steps' recorded times, 72 min of it the randomness step, 48 min the
misspecification step, 24 min the duplicate step and 19 min the local best response step). The CFR, Deep CFR and
exploitation results come from commits `53eb199`, `d09ad62` and `963cee6`. A single `run_phase2` at
commit `348c4d5` reproduced those numbers exactly; only wall-clock timings differ. AIVAT (P2.11,
added after Phase 3) comes from its pre-registered run at `695cb26`, and duplicate dealing for n
players (P2.11b) from its own at `0fb6e53`, the split of the copies' shortfall (P2.11c) from its
own at `2b02bed`, opponents outside the model's family (P2.12) from its own at `8601332`, and local
best response for hold'em (P2.8b) from its own at `24fbc2b`. Full tables:
[`cfr_summary.md`](experiments/results/phase2/cfr/cfr_summary.md),
[`deep_cfr_summary.md`](experiments/results/phase2/deep_cfr/deep_cfr_summary.md),
[`exploit_summary.md`](experiments/results/phase2/exploit/exploit_summary.md),
[`aivat_summary.md`](experiments/results/phase2/aivat/aivat_summary.md),
[`duplicate_summary.md`](experiments/results/phase2/duplicate/duplicate_summary.md),
[`randomness_summary.md`](experiments/results/phase2/randomness/randomness_summary.md),
[`misspec_summary.md`](experiments/results/phase2/misspec/misspec_summary.md),
[`lbr_summary.md`](experiments/results/phase2/lbr/lbr_summary.md).

**Checked against independent references first.** The best response reproduces the published
uniform-policy NashConv (11/12 in Kuhn, 4.747222 in Leduc) and a brute force over all 64 pure
Kuhn strategies. A sequence-form LP (SciPy HiGHS) that shares no code with CFR gives the known
game values −1/18 and −0.0856064. Vectorized CFR equals a textbook recursive implementation on
both games. Everything below rests on these agreements.

### 1. CFR variants: the modern ones are ~1,000× better than vanilla CFR

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="experiments/results/phase2/cfr/cfr_convergence-dark.png">
  <img alt="Exploitability vs iterations on log-log axes for CFR, CFR+, linear CFR and discounted CFR on Kuhn and Leduc, with 1/sqrt(T) and 1/T reference lines" src="experiments/results/phase2/cfr/cfr_convergence.png">
</picture>

| Leduc, exploitability after | 10 it. | 100 it. | 1,000 it. | 10,000 it. |
|---|---|---|---|---|
| CFR (vanilla) | 0.93 | 0.17 | 0.040 | 0.010 |
| CFR+ | 0.61 | 0.013 | 2.6e-4 | 5.7e-6 |
| Linear CFR | 0.72 | 0.034 | 5.2e-3 | 1.1e-3 |
| Discounted CFR (α = 1.5, β = 0, γ = 2) | 0.78 | 7.8e-3 | 1.6e-4 | 8.4e-6 |

* Vanilla CFR tracks its 1/√T rate. CFR+ and discounted CFR run faster than 1/T and finish
  1,200–1,800× below vanilla CFR on Leduc. Full-width runs are deterministic, so each curve is
  one exact run.
* **Linear CFR stalls on Leduc** at 1.1e-3, ~130× worse than DCFR. A *post hoc* ablation of
  the DCFR exponents finds the cause: negative regrets. Discarding them (β = 0, as CFR+ does)
  is worth 4–10× at α = 1 and 41–109× at α = 1.5 after 3,000 iterations. With β = 1, no
  setting of α or γ gets below 1.8e-3.
* **Sampling does not pay in games this small.** At equal work (tree nodes touched),
  external-sampling MCCFR reaches 0.041 [0.038, 0.045] on Leduc after 13.4M nodes, about 80×
  above full-width CFR+ at the same work
  ([figure](experiments/results/phase2/cfr/mccfr_vs_cfr.png)). Linear weighting does not
  help it (0.041). MCCFR is here as the sampled baseline that Deep CFR is compared with.

### 2. Deep CFR learns, but loses to a table in a game this small (a negative result)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="experiments/results/phase2/deep_cfr/deep_cfr_leduc-dark.png">
  <img alt="Exploitability vs traversals for tabular MCCFR, Deep CFR with a perfect regressor, and Deep CFR, with 95% bands over 5 seeds" src="experiments/results/phase2/deep_cfr/deep_cfr_leduc.png">
</picture>

| Leduc, exploitability after | 20,000 traversals | 60,000 | 200,000 |
|---|---|---|---|
| Tabular ES-MCCFR, linear weights | 0.240 [0.211, 0.273] | 0.141 [0.133, 0.150] | 0.072 [0.069, 0.075] |
| Deep CFR with a perfect regressor (ablation) | 0.563 [0.504, 0.628] | 0.180 [0.157, 0.206] | 0.087 [0.074, 0.102] |
| Deep CFR: policy network (its output) | 0.537 [0.408, 0.707] | 0.230 [0.190, 0.278] | 0.161 [0.134, 0.193] |

Deep CFR (Brown et al., 2019) in PyTorch: advantage networks (3×64 MLP, 11k parameters)
retrained from scratch every iteration on reservoir-sampled memories, then a policy network
distilled from the strategy memory. It is compared with tabular external-sampling MCCFR at
matched traversals over 5 seeds (geometric means, 95% t-intervals on the log scale).

* Deep CFR learns (2.37 → 0.16) but ends **2.2× more exploitable** than the table. Its curve
  flattens after ~50 iterations while the table keeps improving.
* A **perfect-regressor ablation** replaces each network with the exact minimizer of its
  training loss. It splits the gap into a cost of batching and sampled targets (×1.2,
  0.072 → 0.087) and a cost of function approximation (×1.85, 0.087 → 0.161).
* Distillation is free: the policy network matches the exact average of the strategies Deep
  CFR played (0.161 vs 0.160).
* This is the expected outcome. Leduc has only 288 strategically distinct information sets, so
  a table is already exact. Deep CFR's case is generalization in games too large for tables,
  which this experiment does not test. Its training budget was tuned on a separate development
  seed, never on reporting seeds.

### 3. Exploiting modeled opponents: large gains, mostly from the population prior

**Setup.** Leduc bots from five archetypes (nit, TAG, LAG, calling station, maniac) with five
interpretable parameters tied to hand-strength buckets. The hero sees a bot's card only at
showdown, the Leduc analog of the information firewall. The model is fit by exact marginal
likelihood over the unseen cards, with an empirical-Bayes prior fit on a separate training
population. The hero then responds with a best response (BR), a restricted Nash response
(RNR, Johanson et al., 2007), or a data-biased response (DBR, Johanson & Bowling, 2009). The
last two are solved exactly as sequence-form LPs. 5 seeds × 30 held-out bots. **Gain** is chips
per hand won above the equilibrium strategy against the same bot. Equilibrium play already wins
+0.277 per hand from these bots, so they are very exploitable.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="experiments/results/phase2/exploit/exploit_by_sample_size-dark.png">
  <img alt="Gain over equilibrium and exploitability of the response vs hands observed, for best response, restricted Nash and data-biased responses, plus a card-blind model" src="experiments/results/phase2/exploit/exploit_by_sample_size.png">
</picture>

| Hands observed | 0 (population model, *post hoc*) | 10 | 100 | 1,000 | 3,000 | Oracle (true parameters) |
|---|---|---|---|---|---|---|
| BR: gain | +0.512 [0.503, 0.522] | +0.591 [0.563, 0.619] | +0.700 | +0.734 | +0.736 | +0.738 |
| BR: exploitability | 0.97 | 1.48 | 1.61 | 1.59 | 1.60 | 1.58 |
| RNR, p = 0.9: gain | +0.508 | +0.581 | +0.675 | +0.702 | +0.705 | +0.706 |
| RNR, p = 0.9: exploitability | 0.45 | 0.70 | 0.71 | 0.69 | 0.69 | 0.69 |
| DBR: gain | | +0.001 | +0.098 | +0.371 | +0.483 | |
| DBR: exploitability | | 0.010 | 0.068 | 0.496 | 0.721 | |

* **Most of the gain needs no observation of this opponent.** The first run looked too good,
  so we added a *post hoc* control. A best response to the population's average bot, with
  zero hands observed, already gains +0.512. Watching the individual adds +0.079
  [0.057, 0.101] after 10 hands and +0.224 [0.201, 0.247] after 3,000. The pre-registered
  numbers did not change on the rerun.
* **Restricted Nash responses buy most of the gain for a fraction of the risk.** RNR with
  p = 0.9 keeps 96–98% of the best response's gain at 43–47% of its exploitability. With
  p = 0.5 it keeps 67–74% of the gain at under 9% of the exploitability.
* **The data-biased response is cautious by design.** It trusts the model only where the hero
  has seen the bot act, so after 10 hands it barely leaves equilibrium (+0.001). It catches up
  only at 3,000 hands (+0.483). Against a correctly specified model that caution is pure cost.
* **A wrong model makes the best response dangerous** (*post hoc*). A card-blind model (three
  action frequencies that ignore hand strength) is fit to the same hands. Its best response
  gains only +0.15 to +0.22 on average, loses to plain equilibrium play against 33–44% of the
  bots, and is exploitable for ~2 chips per hand. An RNR with p = 0.5 on the same wrong model
  gains +0.37 (1.7–2.4× as much) at an exploitability of about 0.26.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="experiments/results/phase2/exploit/exploit_frontier-dark.png">
  <img alt="Gain against the true bot vs exploitability for restricted Nash responses from equilibrium to best response, for models built from 30, 300 and 3000 hands, the oracle and the card-blind model" src="experiments/results/phase2/exploit/exploit_frontier.png">
</picture>

### 4. AIVAT: far fewer hands for a win rate, if every hand's cards are shown (P2.11)

A live home game (Phase 5) cannot deal every hand twice and will not reach tens of thousands of
hands. AIVAT (Burch et al., 2018) subtracts, at every step whose probabilities the evaluator
knows (chance and the hero's own decisions), the change in a value function minus its expected
change, and averages over the cards the hero could have held. Each term has mean zero, so the
estimate stays unbiased whatever the value function. In Leduc and in P3.3's push/fold matchups
every estimator's mean and variance are computed exactly from the game tree. Ratios below are
how many times fewer hands an estimator needs than the plain result for the same interval.
12 of 13 pre-registered predictions hold.

* **With every hand's cards shown, AIVAT cuts the hands needed by 27× for an equilibrium hero**
  in Leduc (median ratio over 50 bots, every bot at least 10×; the median bot needs 282 hands
  for ±0.1 chips/hand instead of a median of 6,332) and by 4.3× for an exploiting hero (restricted Nash response, p = 0.9). What it
  cannot remove is the luck in the opponent's decisions, which it cannot price without the
  opponent's strategy.
* **A rough value function keeps much of it.** Values from uniform play still give 9.1×; values
  from 30 CFR+ iterations match the exact equilibrium's (29–30× against 27×).
* **Duplicate dealing adds little on top**: 1.02× for the equilibrium hero, 1.24× for the
  exploiting hero.
* **Without the opponent's cards, almost nothing is left.** An estimator that never uses them,
  not even those shown at a showdown, gains 1.04–1.05× in Leduc and 1.14–1.20× in push/fold.
  Correcting the board as if the opponent's card were uniform over the unseen cards gives
  1.5–1.9×, but is biased: with the equilibrium's values by up to 0.058 chips/hand for the
  exploiting hero, more than half the ±0.1 the intervals aim for.
* **Push/fold, Nash hero:** 29×, 70× and 22× fewer hands than all-in EV at 5, 10 and 20 bb
  (median ratios over the five archetype bots); the median bot needs 60, 45 and 206 hands for
  ±0.05 bb/hand, against medians of 1,737, 4,329 and 10,796 for all-in EV.
* **In self-play AIVAT has exactly zero variance** (the paper's Table 1: 0.0064 chips/hand). An
  equilibrium mixes only between actions of equal value, so with its own values nothing
  uncorrected changes the value. The plain result's SD, 3.497, matches the paper's 3.513.
* **A failed prediction.** F1 predicted that P3.3's sampled standard deviations would be within
  3% of the exact ones in all 66 estimates; one was 0.957 (5 bb, Nash against Nash, duplicate +
  all-in EV). *Post hoc*: that estimate is nearly always zero (kurtosis 475), so a sampled SD
  from 100,000 pairs has a 3.4% standard error and the miss is z = −1.25; a ±3% band would be
  missed 39% of the time even with exact agreement. Scored with kurtosis-aware standard errors,
  all 65 estimates with variance look like noise (largest |z| 2.92)
  ([`aivat_posthoc_summary.md`](experiments/results/phase2/aivat/aivat_posthoc_summary.md)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="experiments/results/phase2/aivat/aivat_leduc-dark.png">
  <img alt="How many times fewer hands each estimator needs than the plain result in Leduc, for 50 bots, with an equilibrium hero and an exploiting hero: AIVAT about 27 and 4.3 times, the hero's own view about 1.05 times" src="experiments/results/phase2/aivat/aivat_leduc.png">
</picture>

What a live evaluation can claim therefore depends mostly on whether the opponents' cards are
seen after every hand, folded ones included, and AIVAT also needs the hero to play a known
strategy exactly, mixing included. Both are open questions for Phase 4's capture.

### 5. Duplicate dealing at more than two seats (P2.11b)

This section alone leaves the small games, for 6-max no-limit hold'em in simulation. Heads-up,
duplicate dealing plays each deal twice with the seats swapped. With n players
(`engine/duplicate.py`) it plays each deal at n tables with the seats rotated, so every player holds
every seat's cards and position once per deal. A deal then costs n hands, so it pays only if a
player's results at the tables of one deal are negatively correlated. The experiment uses Phase 1's
archetype bots at 100 bb stacks: 500 lineups, 3.8 million hands. Ratios below are how many times
fewer hands duplicate dealing needs than independent dealing for the same interval. All 12
pre-registered predictions hold; their thresholds came from two development seeds and several are
wide on purpose, so that is a replication, not a strong test.

* **Six bots in a random mix need 1.30× fewer hands** (95% CI 1.28 to 1.32; the middle half of the
  players 1.21 to 1.40). Almost no player loses: 1 of 600 has a ratio below 1.
* **The gain stays flat with the number of players:** 1.25× with three bots, 1.29× with two. The
  median correlation between tables is -0.046, -0.100 and -0.224 at six, three and two seats,
  against bounds, -1/(n - 1), of -0.2, -0.5 and -1. *Post hoc*: those are 23%, 20% and 22% of
  perfect cancellation. The ratio depends only on that share, so this restates the flat ratio; why
  the share stays flat was not examined.
* **Even identical players do not rescue it.** Six copies of one bot gain 1.53×, about 35% of
  perfect cancellation (*post hoc*), and six bots of one archetype 1.44×. Only the bots' own
  randomness can stop copies cancelling, since each table draws its own random numbers. Six
  always-call agents do cancel exactly: every per-deal mean over 200 deals is 0 chips.
* **Mixed actions are most of what stops the copies, by an amount that depends on a definition**
  (P2.11c: the copies replayed in 17 conditions, 10.2 million hands; all 33 pre-registered
  predictions hold, thresholds again from two development seeds). When the tables share all the
  bots' random draws, every deal cancels to the chip, so the whole shortfall is draws: 66% of a
  hand's variance, with the cards explaining the other 34%. If tables share a draw at each seat's
  k-th decision on a street, mixed actions take 87% of the shortfall, Monte Carlo equity 11% and
  bet-size noise 2%. If they share one only while the public history matches, it is 53%, 8% and
  38%, since any difference in a bet's size then makes all later draws fresh. Under both rules
  about the whole shortfall stays with only mixed actions live. Switching mixed actions off instead
  gives 7.81×, but those are other bots: a calling station's SD falls about 20-fold. This divides
  the shortfall of copies only, not that of a mix of different bots.
* **It does not make 6-max win rates cheap.** For ±5 bb/100 in a random mix the median player needs
  940,565 independent hands and 713,764 duplicate ones.
* **Depth may matter more than seats** (*post hoc*, not an experiment: the bots and heroes differ
  too). Heads-up at 100 bb these bots gain 1.29×; heads-up push/fold at 5 to 20 bb, where every hand
  is an all-in or a fold (P3.3), gains 2.06×.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="experiments/results/phase2/duplicate/duplicate_players-dark.png">
  <img alt="How many times fewer hands duplicate dealing needs for random mixes of two, three and six bots: about 1.3 times at each size, against about 2.06 times for heads-up push/fold" src="experiments/results/phase2/duplicate/duplicate_players.png">
</picture>

A live table cannot deal the same cards twice, so this is a tool for simulated evaluations only.

### 6. When the model is wrong (P2.12)

Section 3's bots all come from the family the model fits. This experiment uses the same 150 bots
with rules the family cannot express: ignoring the board, playing by street or by seat, raising only
when strong, noise at every decision, three quarters equilibrium, and the equilibrium itself. Others
model the hero and adapt, either inside the family or freely over the whole strategy. How far each
opponent lies from the family is measured before any hero plays: the KL divergence to its closest
family member, from the hero's view. Even the closest one would be told apart in about 120 hands. A
control repeats section 3's numbers exactly. Of 23 pre-registered predictions, 22 hold; their
thresholds came from two development seeds.

* **Against fixed bots outside the family, best response keeps 64–83% of the available gain**
  (97% for a quarter dose of the street rule), and more data would not help. With unlimited hands,
  best response to the closest family member keeps the same share to within about 0.7 points. It still
  beats equilibrium play against every kind, and loses to it on at most 14% of bots (the
  board-blind kind). Restricted Nash at p = 0.9 keeps 92–102% of best response's gain at 31–54% of
  its exploitability, as inside the family. How far a bot is from the family predicts the cost only
  loosely (rank correlation 0.37).
* **Bots that adapt freely beat the heroes that refit.** A bot that adapts inside the family
  leaves a refitting hero 92–95% of the gain. A bot that steps its whole strategy towards a best
  response to the hero (fictitious play) puts refit best response and restricted Nash at p = 0.9
  behind equilibrium play in the second half of a 2,000-hand session. Against the faster one, over
  the whole session, they do worse than equilibrium play on 97–100% of bots. Restricted Nash at p = 0.5 breaks about even
  (+0.002), and a hero that reads the bot's strategy would gain +0.98.
* **One prediction failed.** Against the faster free adapter, restricted Nash at p = 0.9 was
  predicted to beat best response by at most 0.02. Its gain over best response came out at +0.009
  [−0.005, +0.024], so the interval's upper end is past the bound.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="experiments/results/phase2/misspec/misspec_sessions-dark.png">
  <img alt="Gain over the equilibrium hero in 2,000-hand sessions for seven heroes against five kinds of bot: all positive against fixed and family-adapting bots, most negative against bots that adapt freely, while the clairvoyant reference gains 0.78 and 0.98" src="experiments/results/phase2/misspec/misspec_sessions.png">
</picture>

### 7. How exploitable are the hold'em strategies? Local best response (P2.8b)

Sections 1-6 measure exploitability exactly, which hold'em does not allow: a best response there
needs the whole game tree. Local best response (Lisý and Bowling, 2017) gives a **lower bound**
instead. It knows the opponent's strategy, tracks the opponent's range over all 1,326 hands by
Bayes' rule, and at each decision picks fold, call, a pot-size bet or all-in by a one-step
look-ahead that assumes the hand is then checked down. What it wins is never more than a best
response wins, so the strategy's exploitability is at least that much. Heads-up, blinds 50/100,
each deal played twice with the seats swapped, all-ins scored at their expectation; 2,000 deals
per strategy at 100 bb, 4,000 per push/fold row at 10 bb. All 4 checks and 11 pre-registered
predictions hold (thresholds from two development seeds).

| Strategy (100 bb) | LBR wins, mbb/hand [95% CI] |
|---|---|
| Always check or call | 16,347 [15,339, 17,356] |
| Pot odds (the [play page](#play-against-the-model)'s advisor baseline) | 7,559 [6,911, 8,206] |
| Uniform random | 5,843 [5,173, 6,513] |
| Bot: calling station | 5,797 [5,008, 6,587] |
| Bot: maniac | 5,051 [4,403, 5,700] |
| Bot: loose-aggressive | 1,541 [1,187, 1,896] |
| Bot: tight-aggressive | 1,370 [1,126, 1,614] |
| Bot: nit | 907 [720, 1,094] |
| Check or fold (the most anyone can win from it: the blinds) | 750 [750, 750] |

* **Checked against exact answers first.** Against check/fold LBR wins exactly the blinds. In the
  push/fold game of Phase 3 (10 bb, LBR folds or goes all-in) it lands within 1.8 standard errors
  of the exact exploitability of three threshold strategies (449, 166, 183 against 473, 151, 197
  mbb/hand), and wins +1 [-0, +2] against push/fold Nash.
* **Every hold'em strategy in the repository is very exploitable.** None was built not to be; the
  play page's baseline gives up at least 6.9 bb/hand, nine times what folding every hand loses.
* **The range is what makes the bound useful.** Without range tracking LBR wins 2.0-3.1 bb/hand
  less on the same deals, and against the TAG bot no longer wins at all.
* **An equilibrium protects only the spots it covers.** Push/fold Nash with a pot-odds fallback
  loses 299 [241, 358] mbb/hand at 10 bb once LBR may limp or bet the pot instead of only shoving.

These are lower bounds, never the exploitability itself: a small value would say only that this
look-ahead found little. About 0.1 s per hand (2 ms in push/fold, 166 ms against pot odds); the run
took 19 minutes on 4 workers.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="experiments/results/phase2/lbr/lbr_values-dark.png">
  <img alt="Local best response's winnings with 95% intervals: at 100 bb from 0.75 bb per hand against check/fold to 16.3 against always calling; at 10 bb push/fold the four LBR values sit next to the exact exploitabilities" src="experiments/results/phase2/lbr/lbr_values.png">
</picture>

**What Phase 2 does not show.**

* Section 6 tests a few rules outside the bot family and two ways of adapting, in Leduc only. Other
  departures from the model, and a hero whose model can grow or that detects change, are untested.
* The bots are very exploitable (1.0 chip per hand on average, against 2.37 for uniform random
  play), and only section 6's adaptive bots react to being exploited.
* Apart from section 5's sampled ratios, values are exact expectations. At a real table a strategy
  is judged from sampled results with large variance. Duplicate dealing (`engine/duplicate.py`) and
  AIVAT (`evaluation/aivat.py`, exact for small games) are built and measured for that; hold'em has
  no AIVAT value function yet.
* Leduc is not hold'em. Carrying these methods to no-limit hold'em needs an abstraction
  (Phase 3). Section 7 measures hold'em strategies only from below, heads-up, with LBR knowing the
  opponent's strategy; no exploit engine for hold'em is measured yet.

## Phase 3: a bridge to hold'em

Phase 3 turns hand histories into ranked exploit recommendations. Its first step carries the
Phase 2 solvers to real hold'em with heads-up push/fold. The small blind goes all-in or
folds, and the big blind calls or folds; blinds are 0.5/1 with no ante and stacks of 1–20 bb.
The game is built over the 169 starting-hand classes:

* card-removal deal probabilities are exact;
* the 169×169 matchup equities are Monte Carlo, with 50,000 boards per pair and standard
  error ≤ 0.002.

It has 143k nodes and 338 information sets, and the Phase 2 LP and CFR solve it unchanged.
Reproduce with `python -m experiments.run_phase3 --seed 2026 --only pushfold` (1 min).
Results come from commit `3aa83c2`; see
[`pushfold_summary.md`](experiments/results/phase3/pushfold/pushfold_summary.md).

**Reproduced from one command.** A single `run_phase3 --seed 2026` at commit `98449f0` (about 4
hours on 16 logical processors) reproduced 8 of the 11 steps exactly; only wall-clock timings
differ. The other three differ only through two later changes, both described below. Since schema v2
(P3.10), the import step also accepts the 11 WSOP hands with a big-blind ante (10,012 hands instead
of 10,001; both prediction verdicts unchanged). Since P3.5b made the stability check the only
fallback, some example explanations in the fit-check and confirmation steps are worded as
recommendations (every number identical). Rerun at the commits their results record, those three
steps reproduce exactly too. The committed results are the original runs. Three later speed-ups
(build log Step 39) change no result: every step that uses the changed code gives the same results
as before them. Run back to back with the old code, the adaptive step's quick configuration takes
48% less time and the sequence step's about 12% less. A fourth (build log Step 40) solves each LP of
a restricted Nash sweep after the first starting from the previous one's solution. A rerun with it
changes digits in four steps' JSON files (adaptive, recommendation, fit check and confirmation; the
largest gap is 7.3e-5, in one bot's exploitability); every summary line, figure, choice and
prediction verdict stays the same. Back to back, it cuts the adaptive step's quick configuration
from 27 to 16 s. Its other changes (two replicates at once, the transfer reuse) change no result.
`python -m experiments.compare_runs` lists every difference between two runs ([build log, Step
37](docs/BUILD_LOG.md#step-37-phase-3-wrap-up-one-command-reproduced)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="experiments/results/phase3/pushfold/pushfold_chart-dark.png">
  <img alt="Two 13 by 13 charts of the largest stack at which each starting hand pushes (small blind) or calls (big blind) at Nash equilibrium" src="experiments/results/phase3/pushfold/pushfold_chart.png">
</picture>

* **It matches a published Nash solution.**
  * For calls, all 169 per-hand thresholds are within 0.1 bb of HoldemResources' no-ante
    chart, which is the chart's own resolution.
  * For pushes, 151/169 are within 0.1 bb and 158/169 within 0.25 bb. The rest are hands
    that are nearly indifferent between pushing and folding (EV difference ≤ 0.014 bb).
    Following the published chart wherever the two differ would cost at most 0.21 mbb per
    hand.
* **Independent checks agree.**
  * An exact best response finds every LP solution unexploitable, to 10⁻¹⁵.
  * CFR+ makes the same decision for all 169 hands at 5, 10 and 20 bb.
  * Every hand satisfies the per-hand equilibrium condition, computed from the matchup table
    alone.
* **A first finding:** ranking hands by equity against a random hand is nearly right. Played
  with Nash's range *sizes*, it is exploitable for at most 0.013 bb/hand. Fixed sizes such
  as "push 20%, call 10%" are exploitable for up to 0.56 bb/hand. The size of the range
  matters far more than which hands are in it.
* **A correction to the reference:** the first automated read of the published chart had five
  wrong cells. A second read fixed them, and the corrections are logged in
  `experiments/references/hune_no_ante.json`.

**Modeling and exploiting push/fold opponents (P3.2).** Simulated bots push or call the top
*w*% of hands, with a soft edge. Five archetypes sit on both sides of the equilibrium. The
hero watches a bot for *n* hands at 10 bb, seeing its cards only when a push is called, and
fits one of two models:

* a likelihood model that uses the shown cards, with an exact marginal over hidden ones;
* a frequency model that uses push and call rates only, like a HUD.

It then responds with the Phase 2 engines. The setup is 5 seeds × 30 held-out bots with
exact values (commit `a8ea075`; [`exploit_summary.md`](experiments/results/phase3/exploit/exploit_summary.md)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="experiments/results/phase3/exploit/exploit_gain-dark.png">
  <img alt="Gain over equilibrium vs hands observed for best, restricted Nash and data-biased responses with likelihood and frequency models, for standard and misspecified bots" src="experiments/results/phase3/exploit/exploit_gain.png">
</picture>

* **The reverse of the Leduc result.** A best response to the population's average bot
  *loses* to equilibrium play (−0.007 bb/hand), because the archetypes straddle the
  equilibrium. Watching the individual pays. The best response reaches 58% of the oracle's
  gain (+0.088 bb/hand) after 10 hands, 80% after 30 and 97% after 100.
* **Shown cards help early, then frequencies catch up.** After 10 hands the gain is +0.051
  vs +0.038 bb/hand; from about 300 hands the two models are equal. Range sizes are what
  matter.
* **Hedge while uncertain.** After 10 hands the best response loses to equilibrium against
  26% of bots. Restricted Nash with p = 0.9 gains as much at 55% of the exploitability.
* **A weak control, reported as such.** Against bots that rank hands "pairs first", which
  both models assume wrongly, the best response still captures 99% of the oracle's gain. But
  the two hand orders are close (rank correlation 0.95), so this shows that range size
  dominates, not that misspecification is harmless.

**Playing the solved game in real hands (P3.3).** `PushFoldStrategy` takes a real hand as
one seat sees it (public state and its own two cards) and finds the matching spot in the
solved game: the small blind's first decision, or the big blind facing an all-in, at an
effective stack of 1–20 bb, with blinds 1:2, no ante and everyone else folded. Anything else
(a limp, a min-raise, a deeper stack) goes to a fallback strategy. Firewall tests show that
hands which differ only in the opponent's sealed cards give identical views and identical
advice.

To check the mapping, the strategy played 6.6 million real heads-up hands through PokerKit
behind the advisor: Nash and an exact best response, against the five bot types and Nash, at
5, 10 and 20 bb. Each simulated win rate was compared with the exact value from the abstract
game (commit `9bdab59`;
[`bridge_summary.md`](experiments/results/phase3/bridge/bridge_summary.md)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="experiments/results/phase3/bridge/bridge_check-dark.png">
  <img alt="For each stack and matchup, the difference between the simulated win rate and the exact value with 95% intervals, for the naive estimator and for duplicate dealing plus all-in EV; all intervals straddle zero" src="experiments/results/phase3/bridge/bridge_check.png">
</picture>

* **Real hands match the exact game.** Of 130 z-scores (33 matchups × 4 estimators), 6
  exceed 1.96 (about 5% expected) and the largest is 2.6. Every hand ended preflop. With the
  best estimator the check would catch a discrepancy of 0.003–0.015 bb/hand.
* **Variance reduction, measured.** For a ±0.05 bb/hand interval at 10 bb, the median matchup
  needs 32,073 hands naively, 10,733 with duplicate dealing, 4,339 when called all-ins are
  scored by their equity (all-in EV), and 1,572 with both. Duplicate dealing helps most
  against opponents who play like the hero (5.2× for the LAG, 1.4× for the nit).
* **What this means for Phase 5.** A live home game will not reach tens of thousands of
  hands, and duplicate dealing is impossible at a real table. Win-rate claims there will need
  control variates for every chance node (AIVAT). P2.11 measured them: on top of all-in EV they
  cut the hands needed 22–70× for the Nash hero, but only if every hand's cards are shown and
  the hero plays a known strategy exactly.

**Ranked recommendations with confidence (P3.4).** The recommender takes what the hero has
seen of one opponent, built from completed hand histories only, and ranks the possible
responses: the equilibrium, restricted Nash responses and the best response. Each comes with
a 90% posterior interval for its gain over equilibrium play, its exact exploitability, and a
plain-language explanation that names the hands to start or stop playing. The posterior over
the opponent's ranges comes from importance sampling around a Laplace approximation, and every
candidate is scored exactly against every posterior draw in closed form. Candidates are ranked
by the interval's lower end, so the advice leaves equilibrium only when the deviation gains
with posterior probability above 95%.

The recommender was evaluated on P3.2's 300 held-out bots against their true strategies
(pre-registered; commit `a433bc5`;
[`recommend_summary.md`](experiments/results/phase3/recommend/recommend_summary.md)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="experiments/results/phase3/recommend/recommend_safety-dark.png">
  <img alt="Left: share of bots against which each rule loses to equilibrium play vs hands observed; the lower-bound recommendation stays under 5% while best responses lose to a quarter of bots early. Right: coverage of 90% and one-sided 95% posterior intervals vs hands observed, near nominal for standard bots and falling for misspecified bots" src="experiments/results/phase3/recommend/recommend_safety.png">
</picture>

* **The ranking keeps its promise.** The recommendation loses to equilibrium play against at
  most 2.7% of bots, never by more than 0.031 bb/hand (the prediction was at most 5%). The
  Bayes best response, which maximizes expected gain, loses to 25% of bots after 10 hands.
* **Safety costs gain only while evidence is thin.** After 10 hands the recommendation earns
  16% of the oracle's gain, against 65% for the Bayes best response. After 100 hands it earns
  94% against 97%.
* **The intervals are about right until the model is wrong.** From 10 hands on, the 90%
  intervals contain the true gain 88–94% of the time. With no hands it is 96%: slightly too
  wide, and outside the pre-registered 85–95% band. Against pairs-first bots, coverage falls
  to 55% by 3,000 hands as the posterior concentrates on a slightly wrong answer. Even so, the
  recommendation loses to equilibrium play against at most 5.3% of those bots. Detecting such
  a misfit is the next step.

**Checking the model before trusting it (P3.5).** Before the recommendations are used, two
posterior predictive checks ask whether the opponent plays the way the model assumes. The
*shown-hands* check asks whether the hands it showed at showdowns match the model's hand order,
given the hero's own cards each time. The *stability* check asks whether its push and call rates
stayed put over the session (a CUSUM of residuals). Thresholds are calibrated on bots simulated
from the model itself, so a bot the model describes is flagged about 5% of the time. Two harsher
opponents test them: "connectors-first" bots that rank 54s above KQo (rank correlation 0.48
with the equity order) and "gear-change" bots that switch archetype mid-session (pre-registered;
commit `c4c15d0`;
[`fitcheck_summary.md`](experiments/results/phase3/fitcheck/fitcheck_summary.md)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="experiments/results/phase3/fitcheck/fitcheck_flags-dark.png">
  <img alt="Share of bots flagged by either check vs hands observed: well-specified bots stay near the 5% false-alarm level; connectors-first bots are flagged almost always from 300 hands, gear-change bots from about 1,000, pairs-first bots slowly" src="experiments/results/phase3/fitcheck/fitcheck_flags.png">
</picture>

* **The checks work.** Well-specified bots are flagged 2–9% of the time. Connectors-first bots
  are flagged 76% of the time after 100 hands and 97% after 300. Gear-change bots: 44% after 100
  hands and 88% after 1,000. Pairs-first bots, whose order is close to equity, are caught
  slowly (71% after 3,000).
* **What to do with a flag depends on what broke.** Against gear-changers, trusting the model
  loses to equilibrium play against about 30% of them. Falling back to equilibrium on a flag
  cuts that to 1% by 1,000 hands. Against connectors-first bots, the model's recommendation
  still earns +0.091 bb/hand after 300 hands (the oracle: +0.110) and loses to none of them,
  even though its intervals are wrong. Falling back there throws the gain away.
* **Confirmed on fresh seeds (P3.5b).** Falling back only when the *stability* check fails
  kept most of the gain and all of the safety. That rule was found after seeing the results, so
  it was retested on new seeds with written predictions
  ([`confirm_summary.md`](experiments/results/phase3/confirm/confirm_summary.md)). All three
  held: it loses to 0.7% of gear-changers after 1,000 hands, earns +0.028 to +0.080 bb/hand
  more than falling back on either check against wrong hand orders, and loses to at most 2%
  of those bots. It is now the recommender's default.

**Importing real hand histories (P3.6).** Completed hands can now come from text files in the
open PHH format (Kim 2024), the format of public research data such as the 10,000 hands Pluribus
played against professionals. The importer (`poker_lab/importers/`) replays every hand through
PokerKit's rules and rejects, with a reason, anything that does not replay exactly. It never
invents a missing action, as PokerKit's own loader does, and it never approximates what the
schema cannot hold (at the time straddles, big-blind antes and other variants; schema v2 holds
the first two, P3.10). It works in batches and
offline: there is no folder watching, and online sites' own formats are not read. A
pre-registered experiment measured it (commit `582ac7c`, rerun at `3c1f25c` after it found two
bugs;
[`import_summary.md`](experiments/results/phase3/import/import_summary.md)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="experiments/results/phase3/import/import_faults-dark.png">
  <img alt="For nine kinds of deliberate damage to hand-history files, the share rejected, accepted with a changed record, and accepted with a wrong result, with and without recorded finishing stacks: structural damage is always rejected; with finishing stacks no wrong result gets through; without them up to 35% of changed bet amounts do" src="experiments/results/phase3/import/import_faults.png">
</picture>

* **Nothing is lost on the way in.** 20,000 of 20,000 simulated hands and their redacted copies
  came back identical after export to PHH and import (2 to 9 players, antes, side pots,
  amounts in cents). 10,001 public hands survive import, export and import unchanged.
* **Damage is caught, or it is harmless.** 33,540 deliberately damaged files: every dropped,
  swapped, misattributed or cut-short action was rejected. With the file's finishing stacks
  as a checksum, no damage produced a wrong result. Without them up to 35% of changed bet
  amounts did. Some changes no check can see, such as the size of a bet nobody called or a
  folded player's card, so imported data is only as good as its source.
* **The experiment found bugs the unit tests had missed.** Its first run crashed on 40 files
  that dealt a card twice: PokerKit only warns about a repeated card, then fails an internal
  assertion. It also found 8 cases where a show "repaired" a repeated card into an accepted
  hand. Both are fixed and covered by regression tests. A second prediction failed for a
  different reason. PokerKit's own loader disagrees on 8 of the 10,001 public hands. In each
  one the file splits an odd chip into halves and PokerKit gives it to one winner (post hoc).
* **Real players are not the bots.** All 10,000 Pluribus hands import. The 13 professionals
  play preflop between the Phase 1 TAG and LAG bots (VPIP 27%, PFR 18%), but they reach
  showdown after the flop 30% of the time, where every bot archetype averages 43–70%.

**Priors from real players, and do the bot-trained models transfer? (P3.7).** A survey of
public hand histories found one in-scope source of multi-way human play: the 13 professionals
of the Pluribus hands (data scraped from online sites and play-money games logged by a bot stay
out). A pre-registered experiment fit priors to them, scored each one leave-one-player-out, and
ran the Phase 1 classifier and action models on them, with a control of Phase 1 bots replaying
the professionals' seats (commit `9fce42a`;
[`priors_summary.md`](experiments/results/phase3/priors/priors_summary.md)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="experiments/results/phase3/priors/priors_estimation-dark.png">
  <img alt="Estimation error of a player's statistics against hands observed, for a uniform prior, a prior fit to the Phase 1 bots and a prior fit to the other professionals: on the professionals, the professionals' prior is off by under 5 points from 25 hands while the others start at 10 to 14; on the bots, the professionals' prior is the worst of the three" src="experiments/results/phase3/priors/priors_estimation.png">
</picture>

* **A prior from the right population is worth hundreds of hands.** Fit to the other twelve
  professionals, it estimates a new professional's statistics to within 4.8 points after 25
  hands (mean over ten statistics), better than the uniform default does after 1,000 (4.9).
  The professionals are far more alike than the bots: between-player spreads of 1.2 to 8.2
  points, against 6.6 to 19.2.
* **And a liability anywhere else.** On the Phase 1 bots the same prior is worse than uniform
  for 8 of 10 statistics. So nothing is shipped from these data: `ProfileStore.refit_priors`
  refits on your own players, now from 8 of them (was 30; by the pre-registered rule, a refit
  helps from 2 professionals but needs 8 bots).
* **The bot-trained classifier does not transfer.** A new support check flags every
  professional's profile as unlike any training archetype from 200 hands (held-out bots: at
  most 5.8%). The classifier still calls them TAG or LAG, and a label-free consistency check
  finds its confidence 0.12 to 0.14 too high.
* **Real players need a model trained on real players.** Predicting the next action, a model
  trained on bots is 0.08 to 0.12 nats per decision worse than one trained on the other
  professionals, and a player's own profile adds at most 3.8% (on bots it cut the log-loss by
  11-13%).
* **Five of 13 predictions failed.** The professionals' prior beats the defaults clearly up to
  100 hands but not for every statistic at 200; the profile gain crossed 3% once; the
  calibration gap was not significant from 100 hands; and the control: bots in the
  professionals' seats were flagged 24-56% at 500 to 2,000 hands, so at large samples the
  support check also reacts to who sits at the table.

**Raw action sequences against hand-written stats (P3.8).** Phase 1's classifier sees a
player through ten hand-written rates and two sizes. A PyTorch model reads every decision of
every hand instead: a GRU over each hand's decisions (public situation, action, bet size),
and a summary over hands built as learned shrunk rates, Phase 1's own recipe with stats the
network chooses. It was compared on Phase 1's replicates (re-simulated and checked identical),
windows and metrics, with two ablations and a test with five times the training bots
(pre-registered at commit `c4578ea`;
[`sequence_summary.md`](experiments/results/phase3/sequence/sequence_summary.md)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="experiments/results/phase3/sequence/sequence_scale-dark.png">
  <img alt="Log-loss against hands observed for four models, each with Phase 1's 300 training bots (dashed) and with 1,500 (solid): the logistic model on hand-written stats barely changes, while boosted trees and the two neural networks improve by 0.03 to 0.08 nats" src="experiments/results/phase3/sequence/sequence_scale.png">
</picture>

* **With Phase 1's 300 training bots the hand-written stats win.** The sequence model ties the
  logistic model at 50 to 100 hands and falls behind with more (92.5% against 95.7% accuracy
  at 2,000 hands; 228 hands to reach 90% against 194). It never beats it (A1 holds).
* **The order of decisions and the raw tokens add nothing.** Reading a hand in order changes
  the log-loss by -0.012 to +0.009 nats against summing it; the same network fed each hand's
  stats counters is within 0.012 of the token version. The gap is the learner, not the
  information.
* **It was a shortage of players.** With 1,500 training bots the logistic model moves by at
  most 0.012 nats (its features limit it), the networks gain 0.03 to 0.06 and edge ahead of it
  by up to 0.019, and boosted trees become the best model from 500 hands. One prediction
  failed this way: the networks were expected to stay within 0.03 of the logistic model, and
  the intervals of their lead reach +0.041.
* **No better on real players.** On the Pluribus professionals the sequence model is more
  overconfident than the logistic model (by 0.15 to 0.17 against 0.12 to 0.14 at 25-100 hands,
  relative to bots), and the two bot-trained classifiers give a professional the same
  archetype in only 33-48% of windows (83-94% on bots). The logistic model stays the default.

**Full hold'em next-action prediction (Step 48).** A CPU pilot generated 46,400 heads-up
hands and evaluated a separate six-player fit on Pluribus. With 100 earlier hands, the
MLP cut log loss by 0.0316 nats per decision against unseen heads-up policy families.
Its smaller gain on held-out archetypes had a 95% interval spanning zero, and the
boosted tree scored better on the six-player human benchmark. The MLP missed the
pre-registered gate for an exploit comparison. The results explorer shows the history
curves and street breakdowns.

**Larger predictors on CUDA (Step 49).** A residual MLP and Transformer trained on
80,000 heads-up hands. In a matched 40,000-hand residual fit, the RTX 4060 took
5.2 seconds and the CPU took 49.6 seconds. The residual MLP led on unseen heads-up
policies at 100 prior hands. The compact MLP led on held-out archetypes, and the
boosted tree led on the six-player human benchmark. The residual MLP missed the
pre-registered gate for an exploitation study.

**Schema v2: big-blind antes, straddles and minimum bets (P3.10).** Schema v1 described a
table's forced bets as two blinds and an ante for every seat. Modern tournaments use a big-blind
ante (the big blind antes for the whole table), live games use straddles, and some records set
a minimum bet other than the big blind. `TableConfig` now holds all three. Every forced post is
checked against the table's rules by a second implementation independent of PokerKit, and
version 1 files are read by migrating them. A pre-registered experiment checked it (commit
`4c4e373`, results from `568cde3`;
[`schema_summary.md`](experiments/results/phase3/schema/schema_summary.md)).

* **Every component agrees at every new structure.** 10,000 hands at 400 random tables (big-blind
  antes, straddles, double and button straddles, minimum bets of 2 and 0.5 bb) and their
  redacted copies: the rules check, unmodified PokerKit, JSON and PHH agree on every one.
* **One prediction failed, on split cents.** PokerKit's own PHH loader differs on 5 of the
  10,000 hands by more than the pre-registered one-unit allowance. All five are pots split three
  or more ways in cents: PokerKit gives a split pot's whole remainder to the first winner, and
  the loader, reading cents as decimals, splits it exactly. Post hoc, every one of the 73 hands
  where the loader differed at all agrees when written in whole units.
* **Old files read back exactly.** The schema v1 code itself, run from a git worktree, wrote
  20,000 hands (P3.6's tables and the Pluribus hands); the new code reads every one as exactly
  the hand it makes itself. Phase 1, re-simulated from scratch, reproduces its published
  numbers exactly.
* **The WSOP hold'em hands import.** All 11 no-limit hold'em hands of the 2023 WSOP Event #43
  final table (big-blind ante 1.5 bb) now import, PokerKit's loader agrees on them, and they
  survive export and import. The 76 files still rejected are other games.

**Opponents that adapt to the hero (P3.9).** Every exploit so far was judged against a bot that
keeps its strategy. Here the bots answer, as a player with a HUD would: every 25 hands they move
toward a best response to how often the hero pushes and calls. Slow adapters take 10% steps and
weigh the hero's actions with a half-life of 200 hands; fast ones take 50% steps with a 50-hand
half-life; a third kind adapts only its calls. Six heroes play 2,000-hand sessions against
copies of the same bots, from the same cards: equilibrium play, an exploit fitted once and kept,
P3.4's recommender refitted every 50 hands (on all hands or the last 300), the Bayes best
response without safeguards, and a clairvoyant reference that reads the bot's current strategy.
Each 25-hand block is scored by the exact value of the two strategies in force (pre-registered;
commit `10aff6e`;
[`adaptive_summary.md`](experiments/results/phase3/adaptive/adaptive_summary.md)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="experiments/results/phase3/adaptive/adaptive_gain-dark.png">
  <img alt="Gain over equilibrium play against hands into the session for five heroes, in four panels: against static bots every exploiting hero gains about 0.08 bb/hand; against slow and fast adapters the curves settle near zero, except fitting once, which loses up to 0.067 bb/hand; against bots that adapt only their calls, refitting gains about 0.025" src="experiments/results/phase3/adaptive/adaptive_gain.png">
</picture>

* **Adaptation takes the money off the table, for everyone.** Against slow and fast adapters,
  equilibrium play wins +0.020 and +0.021 bb/hand, a quarter of its +0.086 against the same
  bots static. The bots best-respond to the hero, and the best response to equilibrium play is
  close to equilibrium play, so they fix most of their leaks whatever the hero does. Even a hero
  that reads the bot's current strategy gains at most +0.004 bb/hand over equilibrium play.
* **The safeguards hold.** P3.4's recommender, refitting with P3.5's stability check, stays
  within 0.002 bb/hand of equilibrium play against adapters (+0.0011 and −0.0012). The check
  sees the bots drift and falls back to equilibrium on 64% and 49% of refits from hand 1,000 on,
  against 4% for bots that keep still. Against static bots refitting keeps 94% of the
  clairvoyant's gain.
* **The costly mistakes are the ones without safeguards.** An exploit fitted once and kept does
  0.050 bb/hand worse than equilibrium play against slow adapters, and worse against 78% of
  them. A best response refitted without safeguards does 0.0049 bb/hand worse against fast
  adapters, and worse against 98% of them.
* **What survives is the leak a player does not fix.** Against bots that adapt only their
  calls, refitting still gains +0.025 bb/hand, 85% of the clairvoyant's gain. All eight
  predictions hold.
* **Post hoc: a shorter memory is not the fix.** Refitting on the last 300 hands gains 0.001
  bb/hand more than refitting on all hands against slow adapters, and 0.001 and 0.002 less
  against fast and calls-only adapters (paired 95% intervals exclude zero).

**A neural heads-up opponent (Steps 63-66).** Five small MLPs read a decision (the cards, the
board, the pot, the stacks and the betting so far) and predict what each fold or raise gains over
checking or calling. The training labels replay simulated decisions with the network itself
finishing the hand, and charge for the size of the swing, because the goal is to win matches, not
only chips. Two pre-registered studies, each run once on seed 2026, tested it.

* **It wins more matches against bots than the computed look-ahead opponent.** The first network
  won 91.5% of 2,400 matches from 100 bb against 79.2%, a paired difference of +0.123
  [+0.105, +0.141] over 120 opponents (commit `93ecfa2`;
  [report](experiments/results/phase3/holdem_betting_risk/report.json)).
* **It then lost to that opponent head to head.** The same network won only 18.0% [15.5%, 20.5%]
  of its matches against the computed opponent, which re-raises far more than the bots it had
  trained on.
* **Training on duels repaired that, and the new network qualified.** It trained on extra decisions
  against an equal mix of the computed opponent, pot odds and itself, and had to pass four rules
  (commit `113bf73`; reports in
  [`holdem_qualification/`](experiments/results/phase3/holdem_qualification/)):

| Seed 2026, share of matches won | New network | Computed opponent | Difference or share, 95% interval |
|---|---|---|---|
| 120 new stationary bots | 89.3% | 78.8% | +0.105 [+0.083, +0.127] |
| 120 bots that adapt to aggression | 90.0% | 78.4% | +0.116 [+0.097, +0.135] |
| Head to head with the computed opponent | 70.25% | 29.75% | 0.7025 [0.672, 0.733] |
| Head to head with pot odds | 60.0% | | 0.600 [0.568, 0.632] |

* **The repair had a price.** Against stationary bots the new network wins 0.024 [0.009, 0.039]
  fewer of its matches than the first one. That is less than the predicted 0.07, and against
  adapting bots the difference (−0.007 [−0.022, +0.008]) cannot be told from zero, so that part of
  the prediction failed. It also wins fewer duels against pot odds (0.600, where the first network
  had 0.718).
* **Limits.** The bots come from the family it trained on, and both duel opponents were training
  opponents, so another kind of player may still find a weakness. Its exploitability has not been
  measured, and neither has its play against people.

## Quickstart

Requires Python ≥ 3.11 (developed on 3.13, Windows 11).

```bash
pip install -e ".[dev]"          # numpy, pandas, scipy, scikit-learn, matplotlib, pyyaml, pokerkit, phevaluator
pip install -e ".[dev,nn]"       # adds PyTorch (CPU is enough) for Deep CFR and the sequence model
python -m pytest                 # full test suite
python -m ruff check .           # lint

# Reproduce every Phase 1 experiment from one master seed
python -m experiments.run_phase1 --seed 2026          # full run: 5 seeds x 150k hands, ~11 min on 16 logical processors
python -m experiments.run_phase1 --seed 2026 --quick  # smoke test, ~1 min (not for reporting)

# Reproduce every Phase 2 experiment (Deep CFR is skipped if PyTorch is missing)
python -m experiments.run_phase2 --seed 2026
python -m experiments.run_phase2 --seed 2026 --quick  # smoke test (not for reporting)
python -m experiments.run_phase2 --seed 2026 --only exploit   # choose from cfr, deep_cfr, exploit, aivat, duplicate, randomness, misspec, lbr
python -m experiments.phase2_lbr --seed 2026          # local best response for hold'em (P2.8b), ~19 min on 4 workers

# Reproduce every Phase 3 experiment: push/fold solved and checked (1 min), opponents modeled
# (4 min), the solved strategy played through the real engine (21 min), recommendations evaluated
# (3 min), model-fit checks evaluated (7 min), the fallback rule confirmed on fresh seeds (7 min),
# hand histories imported and checked (1 min; downloads 12 MB of public PHH data once),
# priors fit to real players and transfer checks (9-14 min with the Phase 1 simulation cache),
# the sequence model against Phase 1's classifier (1.4 h; needs PyTorch),
# schema v2 checked and the v1 code's output migrated (1 min; needs git history),
# opponents that adapt (1.6 h). Keep the machine awake: a sleeping laptop pauses the run.
python -m experiments.run_phase3 --seed 2026          # ~4 h on 16 logical processors
python -m experiments.run_phase3 --seed 2026 --only priors   # one step: pushfold, exploit, bridge, recommend, fitcheck, confirm, import, priors, sequence, schema or adaptive
python -m experiments.run_phase3 --seed 2026 --out ../rerun/phase3   # write elsewhere, to check a reproduction
python -m experiments.run_phase3 --seed 2026 --only sequence --sequence-jobs 2   # two replicates at once: same results, needs about 10 GB free
python -m experiments.compare_runs experiments/results/phase3 ../rerun/phase3   # every difference outside provenance and timing
python -m poker_lab.importers DIR --out hands.jsonl.gz --no-rake   # import PHH files (completed hands, batch)
python -m poker_lab.games.preflop                     # optional: regenerate the matchup table (~5 min)
```

Outputs go to `experiments/results/phase1/`, `experiments/results/phase2/{cfr,deep_cfr,exploit}/`
and `experiments/results/phase3/<step>/`.
Each step writes a JSON file with every number (per seed and aggregated, plus seed, config, git
commit, dirty flag and package versions), a markdown summary, and figures in light and `-dark`
variants. Phase 1's simulated hands are cached in `experiments/cache/` (git-ignored) so
analyses can be re-run without re-simulating.

## Play against the model

```bash
python -m poker_lab.play          # opens http://127.0.0.1:8790/ (--port, --data-dir, --no-browser)
```

A local web page (Python's standard library, vanilla JS, nothing loaded from outside, bound to
127.0.0.1) with two games:

* **Heads-up push/fold at 5-20 bb.** The model is the Phase 3 pipeline with you as its opponent: it
  learns your push and call ranges from completed hands only (your cards count only when you show
  them), refits after every hand, and plays the ranked recommendation (P3.4), falling back to the
  equilibrium when the stability check fails (P3.5b). The first session at a stack calibrates the
  fit checks once (a minute or two) and caches them.
* **No-limit hold'em,** heads-up or six-handed, against Phase 1's archetype bots or advisors. The
  model profiles you (shrunk stats, archetype probabilities from the bot-trained classifier). The
  read and advisor seats remember your completed hands at the same table size and opponent type.
  Select **Fresh model** to start a session from the prior. Earlier hands stay saved. The
  advisors' exploit slot holds a fold-equity rule of thumb, labeled as a heuristic; the slot takes
  any `ExploitEngine`, so another engine plugs in without changing the page. The advisors' baseline
  (pot odds) loses at least 6.9 bb/hand to local best response (Phase 2, section 7), the yardstick
  a computed engine will be measured against.

Select **Heads-up match** under **No-limit hold'em** to start with 100 bb per player and carry
chips across hands at fixed blinds. The match ends when one player busts. **Rematch** starts both
players at 100 bb again. Heads-up, **Learned network (recommended)** is the neural opponent that
qualified in full matches (Step 66). It decides from public information and its own cards, does
not adapt to you, and falls back to the computed opponent if its weights cannot be read. Select
**Computed model (experimental)** to play against the fixed-prior action-value mixture from the
heads-up research.

The heads-up baseline comparison at 100 bb retained pot odds. It won 65.8 bb/100 against
an equal-weight synthetic bot population. TAG, nit and their 50/50 mix each conceded less
to local best response, but all three won less against the same population. The registered
rule required improvement on both measures. See Step 47 in `docs/BUILD_LOG.md` and the
heads-up advisor baseline section of the results explorer.

The model's read of you is a switch, off by default: in push/fold, your estimated ranges, the
response it chose with its gain interval, the fit checks and the exact value of its strategy
against your estimated one. Every session ends with a report, with results in chips and in all-in
EV. Your hands are saved as JSON Lines outside the repository (`POKER_LAB_PLAY_DIR`, default
`%LOCALAPPDATA%/poker_lab/play`). It is a practice game against the program: nothing in it reads
hands from another site or app. Design and math: `docs/BUILD_LOG.md`, Step 44.

For a private launch URL, use `python -m poker_lab.play --require-token` and open the
link printed in the terminal. The token changes each time the server starts.

## How it fits together

```mermaid
flowchart LR
    subgraph sim [Simulation - Phase 1]
      bots[ParametricBot population<br/>ground truth kept separately] --> eng[TableSimulator<br/>PokerKit rules + fast evaluator]
    end
    eng -->|records every event| store[(HandHistoryStore<br/>hole cards sealed until complete)]
    cap[CaptureIngestor<br/>camera + manual log, Phase 4] --> store
    store -->|SeatView: public state + own cards| agents[Agents / Advisor]
    store -->|completed HandHistory| prof[ProfileStore<br/>stats + EB shrinkage]
    prof -->|ProfileSnapshot| adv[Advisor]
    adv --> strat[StrategyProvider<br/>hold'em, Phase 3] & expl[ExploitEngine<br/>small games done in Phase 2]
    store -->|completed hands| evalr[Evaluator<br/>win rate + CIs, Phase 5]
```

* **`schema/`**: the contract between phases. A canonical `HandHistory` (table, seats,
  positions, stacks, blinds, antes, big-blind antes, straddles and the minimum bet, per-card
  `source` + `confidence`, ordered actions by street, showdown, pot awards vs. uncalled returns,
  status), strict JSON Lines serialization with migration of version 1 files, and deep
  validation (forced posts against the table's rules, betting-sequence consistency, chip
  conservation, card uniqueness).
* **`engine/`**: `TableSimulator` wraps [PokerKit](https://github.com/uoftcprg/pokerkit) (MIT),
  which enforces the rules (min-raise and reopening rules, all-ins, side pots). Its pure-Python
  showdown evaluator was ~80% of runtime, so a
  [phevaluator](https://github.com/HenryRLee/PokerHandEvaluator)-backed hand type (Apache-2.0)
  is plugged into PokerKit's `hand_types` extension point. Every simulated hand is replayed
  through *unmodified* PokerKit in the tests, with identical payoffs.
* **`bots/`**: `ParametricBot` with 9 interpretable tendencies (range width, raise share,
  3-bet frequency, continue-vs-raise, c-bet frequency, fold-to-aggression, bluff frequency,
  value aggression, bet size). Five archetypes (nit, TAG, LAG, calling station, maniac) are
  *distributions* over these, so populations vary within types and neighbors overlap.
* **`profiling/`**: stats with explicit opportunity counting (VPIP, PFR, 3-bet, AF, c-bet,
  fold to c-bet, WTSD, W$SD, plus fold to 3-bet, fold to bet, bet and open sizes),
  empirical-Bayes shrinkage, a calibrated archetype classifier, parameter regression,
  public-information decision points and a next-action model, `ProfileStore`, and one
  opponent's push/fold observations from completed hands.
* **`games/`** (Phase 2): Kuhn and Leduc behind one `Game` interface, compiled to flat
  breadth-first arrays so that strategy values, reach probabilities and best responses are
  vectorized NumPy passes over tree levels. Also `TabularPolicy`, exact best response and
  exploitability, and Leduc archetype bots with exact likelihood fitting. Phase 3 adds
  heads-up push/fold hold'em, push/fold bots with a full posterior, and posterior predictive
  model-fit checks (`push_fold_checks.py`).
* **`solvers/`** (Phase 2): sequence-form LP (exact reference), CFR / CFR+ / linear / discounted
  CFR, external-sampling MCCFR, Deep CFR (PyTorch), and restricted Nash and data-biased
  responses as LPs.
* **`exploit/`**: exploit engines. For small games they are exact and take a `TabularPolicy`
  model. For push/fold hold'em, `PushFoldRecommender` ranks responses by a posterior lower
  bound on their gain (P3.4). Per-decision hold'em engines are interfaces and heuristic stubs.
* **`strategy/`, `evaluation/`, `advisor/`, `capture/`**: the Phase 3–5 interfaces with
  docstrings, minimal implementations, and contract tests. `engine/duplicate.py` plays duplicate
  matches for n players (same cards, seats rotated) for low-variance evaluation in simulation.

## Information firewall

Advice may only depend on public information, the hero's own hole cards, and profiles built
from **completed** hands. This is enforced in code, not by convention:

1. A `HandHistory` with status `in_progress` **cannot hold hole cards** (rejected at construction
   and at JSON decoding).
2. While a hand is being played, hole cards live in a private vault inside `HandHistoryStore`.
   The only read path is `store.seat_view(hand_id, seat_key)`: the identity-compared `SeatKey`
   issued at deal time unlocks *that seat's own* cards, and only `complete_hand` releases the
   rest.
3. Decision-making code only ever receives a `SeatView`: public state plus exactly one seat's
   two cards. It is frozen and slotted, and its constructor demands exact types, so a full hand
   history, a PokerKit `State`, a subclass with extra fields, or a `str` subclass carrying hidden
   attributes are all rejected.
4. `Advisor.advise(view, profiles)` accepts exactly a `SeatView` and a `ProfileSnapshot`, and
   refuses snapshots built from the hand being played. `ProfileStore` refuses in-progress
   hands.
5. Tests (`tests/test_store_sealing.py`, `tests/test_advisor_firewall.py`) attempt each
   violation and walk the object graph reachable from every advisor input, asserting that no
   other player's card is reachable.

Limit, stated plainly: in-process Python can always defeat such measures with reflection. The
firewall guards against accidental leakage and honest-but-buggy code, not a malicious caller.

## Limitations and threats to validity

Synthetic bots are easier to profile than people, and these results are an optimistic upper
reference for the home-game phase, not a forecast. Specifically:

* **Stationary, non-adaptive opponents.** Each bot plays one fixed strategy for its whole
  history. People adapt to opponents, tilt, and change gears, so their stats drift and old
  hands are less informative. P3.9 tested push/fold bots that adapt to the hero: they take most
  of the exploitable money off the table, and the recommender's stability check falls back to
  equilibrium play when they move.
* **Stereotyped sizing.** A bot's bet sizes are tied to its archetype with little noise, which
  makes sizing a strong "tell" (quantified in the no-sizing ablation above).
* **A five-type taxonomy is a modeling choice.** Bots are drawn from five archetype
  distributions, so the classifier's probabilities over five types are meaningful here by
  construction. Real players form a continuum, and the parameter regression results are the
  more transferable part.
* **Simplified postflop play.** Bots judge strength by equity against a random hand and go to
  showdown more than typical human regulars (WTSD ~44–51% vs ~25–35%; stations ~70%).
* **No distribution shift.** Test players come from the same archetype mix as training players.
  P3.7 measured what happens on real players (13 professionals): the classifier is outside
  its training range and overconfident, and priors must be refit on the players at hand.
* **Fixed environment.** 6-max, 100 bb stacks reset every hand, no rake, blinds 1/2.
* **Analysis choices made after seeing results are labeled *post hoc*.** The primary model and
  pre-registered metrics were fixed before the reported run: each plan was committed before its
  run (commits marked *pre-registered*), and the build log gives it next to the results.

## Repository layout

```
poker_lab/
  schema/      hand-history model, sealed store, firewalled views, JSONL, validation
  engine/      PokerKit wrapper, Agent interface, fast hand type, replay checker, duplicate matches
  bots/        parameterized bots, archetypes, hand strength, league simulator
  profiling/   stats, shrinkage, features, classifier, support check, regression, action model,
               ProfileStore, push/fold observations from completed hands, hand tokens and a
               PyTorch sequence classifier
  games/       Kuhn, Leduc, heads-up push/fold hold'em, preflop matchups, tree compiler,
               TabularPolicy, best response, Leduc bots + fitting, push/fold bots,
               posterior and model-fit checks
  solvers/     LP, CFR family, MCCFR, Deep CFR, restricted Nash / data-biased responses
  strategy/    StrategyProvider, baselines, push/fold provider over the solved game (Phase 3)
  exploit/     exact small-game exploit engines; ranked push/fold recommendations;
               hold'em ExploitEngine + stubs (Phase 3)
  evaluation/  metrics, intervals, win-rate Evaluator, duplicate dealing, AIVAT control
               variates (exact for small games; Phase 5)
  advisor/     firewalled Advisor + AdvisorAgent                (Phase 3/4)
  capture/     CaptureIngestor: camera + manual logs -> HandHistory (Phase 4)
  importers/   PHH text files -> HandHistory, strictly replayed through PokerKit; exporter; CLI
  play/        play against the model: local web page, push/fold and hold'em sessions, exploit slot
experiments/   run_phase1/2/3.py (one command each), configs/, results/, references/
  explorer/    builds results/explorer.html (one section per quantified result, all phases)
tests/         unit, contract, firewall, differential and end-to-end tests
docs/          BUILD_LOG.md: how every step was built, with the math
```

## Roadmap

| Phase | Goal | What exists now |
|---|---|---|
| 1 | Opponent modeling on synthetic players | **Done**: this README |
| 2 | GTO baseline (CFR / Deep CFR on Kuhn and Leduc), exploit strategies, exploitability measurement | **Done** for small games: this README, including AIVAT measured exactly (P2.11) and duplicate dealing for n players measured at 6-max (P2.11b). For heads-up hold'em, a lower bound on exploitability by local best response (P2.8b) |
| 3 | General framework: hand histories → profiles → type estimates with confidence → ranked exploit recommendations | **Done** for heads-up push/fold and the general pipeline (import, profiles, recommendations, checks), not full hold'em solving. Every step reproduces from one command: push/fold solved exactly (P3.1); push/fold opponents modeled and exploited (P3.2); the solved strategy plays real hands behind the firewall, checked against exact values (P3.3); ranked exploit recommendations with posterior intervals, checked against the truth (P3.4); model-fit checks that flag a wrong or changing opponent model (P3.5), with the fallback rule confirmed on fresh seeds (P3.5b); completed hand histories imported from PHH text files, strictly checked (P3.6); priors fit to real players, a support check, and the bot-trained models tested on professionals (P3.7); a PyTorch sequence model over raw actions, compared with Phase 1's classifier (P3.8); push/fold opponents that adapt to the hero, exploited with and without the recommender's safeguards (P3.9); schema v2 with big-blind antes, straddles and minimum bets (P3.10). Also `ProfileStore`, calibrated classifier, `Advisor` |
| 4 | Home-game capture: camera card recognition + manual action entry → hand histories | `CaptureIngestor` (fusion, typed conflicts, PokerKit replay check), `source`/`confidence` per card |
| 5 | Live evaluation: action-prediction accuracy and win rate with variance reduction | action-prediction metric (reused as-is), `WinRateEvaluator`, duplicate-deal estimator, AIVAT control variates (exact for small games; hold'em needs a value function) |

Next tasks:

* **A computed exploit engine for hold'em**, measured against local best response (section 7):
  LBR's look-ahead against a model fitted from the opponent's hands, for the play page's slot.
* **Phase 2 stretch.** A Leduc hero whose model can grow, or that notices an opponent adapting
  (section 6's open questions).
* **Phase 4.** A card detector with calibrated confidence, an action-entry app that records
  through the sealed store, a review screen for capture conflicts, and a consent and
  data-handling policy for recording other players.
* **Phase 5.** A pre-registered live evaluation: action-prediction accuracy and win rate with
  variance reduction.

## Development

* Tests: `python -m pytest` (543 tests in four processes with pytest-xdist: unit,
  contract, firewall, differential-vs-PokerKit, solver-vs-reference, explorer and end-to-end
  tests; the Deep CFR and sequence-model tests skip without PyTorch). Add `-n 0` to run one file
  in a single process or to debug with `--pdb`.
  Lint/format: `python -m ruff check .` and `python -m ruff format .`.
* Every results file records the seed, the full config, the git commit, whether the working
  tree was dirty, and package versions. Experiments are reproducible from the master seed:
  simulation seeds are derived with `numpy.random.SeedSequence`, cards are dealt from seeded
  RNGs, and results do not depend on the number of worker processes (tested).
* Decisions and their rationale are explained step by step in
  [docs/BUILD_LOG.md](docs/BUILD_LOG.md).

## License

The code is released under the MIT License; see [LICENSE](LICENSE). The hand histories used in
Phase 3 (the PHH dataset, including the Pluribus hands) are not part of this repository: they
are downloaded from their own repository at a pinned commit, and their own terms apply.
