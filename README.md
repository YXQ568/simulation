# Toy Simulation of Symbolic Prediction and Wall-Constraint Learning

Motivated by Crespo-Fernandez, Ray, Silva Filho and Flach (2026), *Continual learning and refinement of causal models through dynamic predicate invention* (arXiv:2602.17217). This is not a reproduction of their method.

This repository contains a grid-world simulation to demonstrate symbolic state prediction and wall-constraint learning for robotic agents. The goal is to test whether an agent can learn the wall constraint rule and improve its state prediction.

## Experiment setup

- An 8 × 8 grid environment.
- Robot actions: move forward, turn left, turn right.
- Walls are static obstacles that block movement.
- Prediction error is measured by counting false positive (FP) and false negative (FN) symbolic facts between the predicted state and the ground-truth state.

## Figures

### Figure 1 (`learning_curve.png`): Prediction error with simple rule learning

![Figure 1](learning_curve.png)

The predictor starts with no wall knowledge. After the first collision, the agent learns the wall constraint rule. Prediction error drops to zero and remains at zero.

Note: FP and FN overlap in this plot because each wall collision generates one FP fact and one FN fact.

### Figure 2 (`Figure_21.png`): Prediction error of a correct built-in predictor

![Figure 2](Figure_21.png)

This predictor already knows the wall constraint from the start. It always predicts correctly, so FP and FN remain zero for all steps.

### Figure 3 (`Figure_22.png`): Prediction error of a buggy predictor

![Figure 3](Figure_22.png)

This naive predictor ignores walls. When it tries to move into a wall, it keeps producing incorrect predictions. The error stays at a constant value and never recovers.

## Key observation

A robot without the wall rule will repeatedly make wrong predictions. By learning the obstacle constraint from experience, the agent can predict action outcomes correctly. This capability is relevant to explicit causal world models, which can support forward planning.

## Limitations

This is only a simplified demonstration, not a full MIL implementation:

- The wall-rule template is predefined rather than automatically invented by MIL.
- Only one constraint, wall collision, is considered.
- The environment is small and deterministic.
- Full MIL systems can discover many general logical rules for richer causal world models.

## How to run

- Python version: 3.10 or later
- Install dependencies and run the experiments:

```bash
pip install matplotlib

python3 "learn.py"
python3 "robot wall.py"
python3 "bug predictor.py"
```
