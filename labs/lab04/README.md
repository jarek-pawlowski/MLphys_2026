---
layout: default
title: "Lab 4 — Physics-Informed Neural Networks and Operator Learning"
---

# Lab 4 — Physics-Informed Neural Networks and Operator Learning

## Goals

After completing this laboratory you should be able to:

- use automatic differentiation to evaluate derivatives;
- construct physics-informed loss functions for differential equations;
- understand the difference between learning a solution and learning a solution operator;
- compare supervised and physics-informed learning.

---

## 1. Preparation

Review:

- ordinary and partial differential equations, initial and boundary conditions;
- finite differences and automatic differentiation;
- physics-informed neural networks (PINNs);
- operator learning and the DeepONet architecture.

---

## 2. Environment

The notebooks use:

- Python 3
- NumPy
- Matplotlib
- PyTorch

GPU is recommended.

---

## 3. Experiments

During the laboratory, we introduce both approaches:

- **PINNs:** solving the RLC circuit equation using a physics-informed neural network;
- **Operator learning:** training a supervised DeepONet to learn the solution operator of the one-dimensional Poisson equation.

---

## 4. Tasks

**Choose one of the following two sets of tasks.** Detailed instructions are provided in the corresponding notebook.

### Option A — Physics-Informed Neural Networks

- Compare finite differences and automatic differentiation in terms of prediction accuracy, physics loss and training time.
- Extend the PINN methodology to solve the (1+1)D time-dependent Schrödinger equation in an infinite potential well.

### Option B — Operator Learning (DeepONet)

- Improve the accuracy of the supervised DeepONet by tuning its hyperparameters.
- Implement physics-informed training without using exact solutions as training targets.
- Compare the accuracy and training time of both approaches. Design and carry out experiments to investigate their generalization capabilities.

---

## 5. Questions

- What is the difference between a PINN and a physics-informed DeepONet?
- Does a small physics loss guarantee an accurate solution?
- Does incorporating physical constraints improve generalization?

---

## 6. Notebooks

- PINNs: [`pinns.ipynb`](pinns.ipynb)
- Operator learning: [`DeepONet_lab.ipynb`](DeepONet_lab.ipynb)

[← Laboratory list](../) · [Course page](https://jarek-pawlowski.github.io/MLphys_2026)
