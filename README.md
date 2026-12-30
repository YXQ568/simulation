# Symbolic Prediction and Simple MIL-style Rule Learning Simulation

This repository contains a grid-world simulation to demonstrate symbolic state prediction and rule learning for robotic agents, inspired by Meta-Interpretive Learning (MIL).
The goal is to test whether an agent can learn the wall constraint rule and improve its state prediction.

## Experiment setup
- An 8 × 8 grid environment.
- Robot actions: move forward, turn left, turn right.
- Walls are static obstacles that block movement.
- Prediction error is measured by counting false positive (FP) and false negative symbolic facts between predicted state and ground truth state.

## Figures
- Figure 1: Prediction error with simple rule learning
  The predictor starts with no wall knowledge. After the first collision, the agent learns the wall constraint rule. Prediction error drops to zero and stays low.
  Note: FP and FN overlap in this plot, because each wall collision generates exactly one FP fact and one FN fact.
- Figure 2: Prediction error of a correct built-in predictor
  This predictor already knows the wall constraint from the start. It always predicts correctly, so FP and FN remain zero for all steps.
- Figure 3: Prediction error of a buggy predictor
  This naive predictor ignores walls. When it tries to move into a wall, it keeps producing incorrect predictions. The error stays at a constant value and never recovers.

## Key observation
A robot without the wall rule will repeatedly make wrong predictions. By learning the obstacle constraint from experience, the agent can predict action outcomes correctly. This capability is the foundation for explicit causal world models, which support forward planning.

## Limitations
This is only a simplified demonstration, not a full MIL implementation:
- The wall rule template is predefined, rather than being automatically invented by MIL.
- Only one constraint (wall collision) is considered.
- The environment is small and deterministic.
- Full MIL systems can discover many general logical rules for richer causal world models.

## How to run
```bash
python3 learn.py
