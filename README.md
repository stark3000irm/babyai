# BabyAI: Language-Conditioned Navigation

An educational study inspired by [BabyAI: A Platform to Study the Sample Efficiency of Grounded Language Learning](https://arxiv.org/abs/1810.08272) (Chevalier-Boisvert et al.).

## Objective
Explore instruction-conditioned navigation in MiniGrid's BabyAI environments.

## Initial experiment
Measure a seeded random-policy baseline on BabyAI-GoToRedBall-v0. Later compare with a learned instruction-conditioned policy using image observations and mission text.

## Run
```bash
pip install -r requirements.txt
python baseline.py
```

## Evaluation
Report episode success rate and mean return. A random policy is a baseline, not a trained VLA model.

## Status
Starter implementation; dependencies and results have not yet been verified. AI-assisted code requires author review. Original BabyAI and MiniGrid research is credited; no upstream code is copied.
