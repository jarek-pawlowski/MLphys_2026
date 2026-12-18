---
layout: default
title: Machine Learning in Physics
---

# Machine Learning in Physics

## Fall 2026

Course materials for **Machine Learning in Physics**.

The course introduces modern machine-learning methods with emphasis on applications to physical problems. It combines lectures with hands-on laboratory classes implemented mainly in Python and PyTorch.

---

## Lecture notes

1. [Machine learning fundamentals](https://drive.google.com/file/d/1ymGTRWMUBF3c6V5DGgkq7T7asiU2ypjm/view?usp=sharing)
2. [Deep neural networks](https://drive.google.com/file/d/1HIgk3xACEN2G_l6e-_JdQ2q3J0Ol9msg/view?usp=sharing)
3. [Convolutional neural networks](https://drive.google.com/file/d/1NCwQzIg9z40FFOPaj-BQb2dkAgKDq9cj/view?usp=sharing)
4. [Group-equivariant neural networks](https://drive.google.com/file/d/18qBoRaCrdJoNQ7622LJigwYwUGaCkaFq/view?usp=sharing)
5. [Graph neural networks](https://drive.google.com/file/d/1uP0gz0vB9X29r6hAtjsOH9uBw2T3Lv1p/view?usp=sharing)
6. [Physics-informed neural networks](https://drive.google.com/file/d/1VTdKUln51qUQpPB9JRFyHzTUl192wHw6/view?usp=sharing)
7. [Operator learning](https://drive.google.com/file/d/14JjiBuwC2Tqe1OiG92SsP40N_vTArW08/view?usp=sharing)
8. Autoencoders and generative models
9. Attention and transformers

If time permits:
10. Recurrent neural networks
11. Self- and semi-supervised learning

[Lecture materials →](lectures/)

---

## Laboratory classes

The laboratories introduce machine-learning methods through numerical experiments and problems motivated by physics.

GPU is recommended.

You have been granted access to WCSS computing resources. Detailed instructions can be found here: [WCSS GPU Guide](https://man.e-science.pl/pl/kdm/slurm/gpu)

I recommend SSH access using SSH keys: [WCSS Access Guide](https://man.e-science.pl/pl/kdm/dostep)

### 1. Preliminary problems — neural-network fundamentals
- simple perceptron networks
- gradient descent and backpropagation
- Universal Approximation Theorem
- Expressivity and generalization
- PyTorch basics

[Lab 1 →](labs/lab01/README.md)

### 2. Image classification
- MNIST classification
- perceptron, deep fully-connected networks and CNNs
- overfitting, regularization and early stopping
- applications to crystal structures

[Lab 2 →](labs/lab02/README.md)

### 3. Group-equivariant CNNs
- symmetries in physical systems
- group actions
- equivariant convolutional networks

[Lab 3 →](labs/lab03/README.md)

### 4. Physics-informed neural networks
- differential equations and neural networks
- automatic differentiation
- physics-informed loss functions
- solving differential equations with PINNs
- operator learning

[Lab 4 →](labs/lab04/README.md)

### 5. Transformer encoder
- attention and self-attention
- transformer encoder
- physics-inspired decoder

[Lab 5 →](labs/lab05/README.md)

[All laboratory materials →](labs/)

---

## Literature

- K. P. Murphy, *Probabilistic Machine Learning: An Introduction* [link →](https://probml.github.io/pml-book/book1.html)
- K. P. Murphy, *Probabilistic Machine Learning: Advanced Topics* [link →](https://probml.github.io/pml-book/book2.html)
- M. M. Bronstein et al., *Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges* [link →](https://geometricdeeplearning.com/)

Other:
- P. Grohs and G. Kutyniok, *Mathematical Aspects of Deep Learning*
- I. Goodfellow, Y. Bengio, and A. Courville, *Deep Learning* [link →](https://www.deeplearningbook.org/)

---

## Evaluation

- **Laboratory projects** — all 5 projects must be completed.
  - The deadline for each project is **3 weeks after the corresponding introductory laboratory**.
  - Projects are evaluated / reports are discussed during the laboratory classes.
  - A very short **1–2 page report** is required for each project.

- **Final written exam** — focused on understanding the main concepts rather than technical details of neural-network architectures.

---

Course webpage: [MLphys_2026 on GitHub](https://jarek-pawlowski.github.io/MLphys_2026)
