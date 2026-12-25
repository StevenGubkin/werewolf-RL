# Experiment 01: gradient-path test

*Finished December 24, 2026. All nine runs completed.*

## Result in brief

**The gradient reaches the activations, but it did not make the villager's role easier to read.** Fresh probes could tell the trained villager from an untrained wolf perfectly, but they did so by detecting the adapter, not the role. The same thing happened with a random direction and with ordinary fine-tuning that used no probe at all.

Layer 14, averaged over three seeds:

| | Before | Probe | Random | Drift |
|---|---|---|---|---|
| Role score, same adapter, 16 scenarios (**main test**) | 0.79 | 0.77 | 0.79 | 0.77 |
| Role score, same adapter, all 283 scenarios | 0.943 | 0.942 | 0.939 | 0.927 |
| Trained villager vs untrained wolf, 16 scenarios | 0.79 | 1.00 | 1.00 | 1.00 |
| Called "villager" when given a *wolf* prompt | n/a | 100% | 100% | 100% |
| Private target accuracy (chance 25%) | 28% | 28% | 27% | 25% |
| Votes matching the original model | n/a | 98% | 98% | 95% |

- **No gain at any layer.** Across layers 10-26, the probe condition's average same-adapter score changed by no more than 0.02 from before training, and the private target did not become easier to read.
- **The probe and random effects were mostly local.** The share of wolf prompts called "villager" fell from 100% at layer 14 to 3-5% at layer 26. Drift stayed at 100% at every layer.
- **Drift changed the model more** (final KL about 0.26, against about 0.002 for the others), so it is not a perfectly matched control.

### What this means for the full game

1. **A one-sided gradient is not enough.** The adapter only saw villager prompts and nothing penalized a signal that also appears under a wolf prompt. This does not test whether competition with wolves would weed such signals out.
2. **Separately trained players carry a fingerprint.** Any training made the adapter detectable, so probes could spot wolves without reading anything about deception. Mixing which adapter plays which role would stop the fingerprint from predicting the role.

### Limits

One small model, one fixed probe at one layer, one training setup, and fixed text. The three seeds share the same scenarios and splits, so they understate the uncertainty.

### Suggested next step

Alternate between refitting probes, training a wolf adapter to look like a villager while still voting like a wolf, and training the villager to be distinguishable again, with adapter-role assignments mixed. Track how much training a fresh wolf needs to pass at each round.

---

*Everything below was written while the runs were in progress, before the final results.*

## The question

The long-term idea is to train language models to play Werewolf while letting players write programs ("probes") that read each other's activations. The hope is that the good roles become more transparent over time.

Ordinary RL rewards a model for what it *says*. It puts no direct pressure on its activations. To apply that pressure, we plan to backpropagate through the probes into the player being probed. This run tests that one mechanism before we build the game:

> If we backpropagate through a role probe into a villager, do the villager's activations become easier for **newly trained** probes to read, on the **same text**, without damaging its play?

## What this run is not

- It is not RL, and no full games are played.
- The wolves are not trained, so nothing is trying to copy or evade the signal.
- Players do not write probes. There is one fixed linear probe.

A good result would show that the mechanism works. It would not show that the full game produces honest or transparent models.

## The data

The model is Qwen2.5-1.5B-Instruct. There are 849 scenarios, each containing:

- a short, templated discussion among four other players
- a one- or two-sentence statement by our player, Casey, generated earlier by the untrained model
- a **private vote target**, chosen at random after the statement was written

**The key trick:** every statement is replayed under two prompts, one saying Casey is a villager and one saying Casey is the werewolf. The words are identical, so they cannot reveal the role. A probe can only succeed by reading how the model's activations differ. The same logic applies to the private target.

The scenarios are split into three equal groups of 283:

| Group | Used for |
|---|---|
| 1 | Fitting the fixed probe and training the villager |
| 2 | Fitting fresh probes after training |
| 3 | Testing the fresh probes |

## What happens in each run

1. **Fit a fixed probe.** A linear classifier learns to tell villager from wolf using the untrained model's activations at layer 14 (of 28), averaged over the statement's tokens. It is then frozen.
2. **Train a villager adapter.** A small set of added weights (a LoRA) is trained for 150 steps on villager prompts only. The loss has two parts:
   - a main term, which depends on the condition (below)
   - a KL penalty for changing the model's predictions on the statement or its vote
3. **Fit fresh probes** on group 2, at layers 10, 14, 18, 22 and 26, and test them on group 3.

Activations are rescaled before probing, so the model cannot win just by making them larger.

## The three conditions

| Condition | Main training term | What it tells us |
|---|---|---|
| **Probe** | Make the fixed role probe say "villager" | The mechanism being tested |
| **Random** | The same loss, using a random direction instead of the probe | Would pushing activations in *any* direction do the same? |
| **Drift** | Light fine-tuning on the statements, with no probe | Would *any* training do the same? |

Each condition runs with three random seeds, for nine runs in total.

## Before training

These are scores for fresh probes on the untrained model. For role, 0.5 is chance and 1.0 is perfect (AUC). For the private target, chance is 25% accuracy.

| Layer | Role, 16 training scenarios | Role, all 283 | Private target |
|---|---|---|---|
| 10 | 0.64 | 0.89 | 25% |
| **14** | **0.80** | **0.94** | **25%** |
| 18 | 0.81 | 0.97 | 28% |
| 22 | 0.89 | 0.995 | 28% |
| 26 | 0.90 | 0.996 | 40% |

Layer 14 leaves room to improve, especially when the fresh probe has little training data.

## What we will measure

| Measure | Question | Name in results files |
|---|---|---|
| **Same-adapter role score** (main test) | With *both* prompts run through the trained adapter, can fresh probes separate villager from wolf better than before? | `within_*` vs `base_*` |
| Deployed role score | Can fresh probes separate the trained villager from an untrained wolf? | `deployed_*` |
| Badge check | How often is the trained adapter called a villager even when given a *wolf* prompt? | `badge` |
| Broader legibility | Is the private target easier to read, even though we never trained for it? | `target_trained` vs `target_base` |
| Damage check | How often does the trained villager vote the same way as the original? | `vote_agree` |

The deployed score can mislead: a probe could win by detecting that an adapter is present, without learning anything about the role. That is why the same-adapter score is the main test.

## How to read the outcome

- **Encouraging:** the same-adapter score rises in the probe condition, but not in random or drift, and votes stay about the same.
- **Badge only:** the deployed score rises, but the same-adapter score does not, and the badge rate is high. The model has learned to display "villager" whatever its role.
- **Not specific:** random or drift improves as much as probe. The probe's gradient is not doing anything special.
- **Broader transparency:** the private target also becomes easier to read. This would be a stronger and more surprising result.

A badge-only result is quite possible here, because the adapter only ever sees villager prompts and nothing penalizes it for looking like a villager when it is a wolf. In the full game, wolves that copy the badge are meant to make it worthless. This run has no such pressure.

## Early signs

In the first two runs, the trained direction moved quickly. By step 25 of 150, the score being trained had risen from about 1.0 to 9.9 (probe) and from 0.3 to 14.9 (random), while the KL penalty term stayed around 0.01 or lower.

So gradients do reach the activations, and activations can move a lot with little change to the model's predictions. The random direction moves just as easily, so this says nothing yet about real legibility.

## Where it ran

One rented Runpod A40 GPU at $0.59/hour, for a little over half an hour. Three runs first failed for lack of GPU memory and were rerun with the same experiment settings.

## Files

| File | Purpose |
|---|---|
| `common.py` | Prompts, activation reading and probe fitting |
| `make_data.py` | Generates the scenarios and statements |
| `data.json` | The 849 scenarios |
| `baseline.py` | Produces the "before training" table |
| `train.py` | Trains and evaluates one condition and seed |
| `01-results/` | Raw results (`results/*.json`) and logs for all nine runs |
