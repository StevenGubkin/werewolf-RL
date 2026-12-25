# Werewolf RL: can players learn to be transparent?

An early-stage AI alignment experiment.

**The idea:** train language models with reinforcement learning to play the social deduction game Werewolf, with a twist. Players may write programs that probe each other's activations (not weights) to help work out who is who. The hope is that the "good" roles become more and more transparent over time, because being readable helps them win.

**The open question:** will that pressure produce real transparency, or only cheap signals that wolves can copy?

## Status

The full game has not been built. We are testing the underlying mechanisms first, on a small model (Qwen2.5-1.5B-Instruct).

| Experiment | Question | Result |
|---|---|---|
| [01: gradient path](01-gradient-path-test.md) | Does backpropagating through a role probe make a villager easier for *new* probes to read? | **No.** It changed activations but did not make the role more readable. Any trained adapter was also detectable, whatever its role. |

Next: test whether wolves that copy a signal force villagers towards signals that are harder to fake.

## Running experiment 01

You will need a GPU. Training used up to about 27 GB of memory per run.

```
pip install -r requirements.txt
python baseline.py          # probe scores before training
python train.py probe 0     # condition (probe, random or drift) and seed
```

`data.json` is included. `make_data.py` regenerates it, but the sampled text may differ on other hardware. The published runs also set `LAYERS='[10,14,18,22,26]'`.

The code and write-ups were developed with Claude Code.
