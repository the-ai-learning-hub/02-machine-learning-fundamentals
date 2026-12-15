# 03 · Reinforcement learning

Agents that learn **from rewards alone**, by trial and error: a robot in a gridworld and a dinosaur jumping over cacti. And an alternative: **learning by copying** a teacher. 🏠 [Lesson 02](../README.md) · 📖 [Slides](https://the-ai-learning-hub.github.io/02-machine-learning-fundamentals/#rl) (with the live demo)

| Notebook | Question | Time | Open |
|---|---|---|---|
| [04 · Gridworld and imitation](04_Gridworld_Imitation.ipynb) | Learn from rewards or by copying a teacher? | 40 min | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/the-ai-learning-hub/02-machine-learning-fundamentals/blob/main/03_reinforcement_learning/04_Gridworld_Imitation.ipynb) |
| [05 · The dino game](05_Dino_Game.ipynb) | How does a dinosaur learn to jump over cacti? | 40 min | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/the-ai-learning-hub/02-machine-learning-fundamentals/blob/main/03_reinforcement_learning/05_Dino_Game.ipynb) |

## 🎯 Goals

- Describe an RL problem: agent, environment, state, action, reward, episode.
- Train **Q-learning** and read the «robot's notebook» (Q-table), the policy and the score curve; see **explore vs exploit** (ε) in action.
- See ***reward hacking*** live: a badly designed reward (the coin, points for jumping) ruins the goal.
- **Imitation learning**: the class plays the gridworld with buttons and a model learns to copy them (and also copies the mistakes of a bad teacher).
- **Neuroevolution**: 50 dinosaurs with small «brains» (neural networks, the topic of the next lesson) that evolve generation after generation; compare with Q-learning.

🎛️ **Interactive:** play with ←↑↓→, α/γ/episode sliders, choose the dinosaur's reward and retrain, watch the agent play.

## 📋 Prerequisites

The slides for the Reinforcement learning section. Each notebook runs on CPU in about a minute or less.
