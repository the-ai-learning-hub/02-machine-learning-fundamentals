# 02 · Unsupervised learning

Measurements of 344 Antarctic penguins, **without the species**: can the algorithms find the groups on their own? At the end we open the envelope and compare. 🏠 [Lesson 02](../README.md) · 📖 [Slides](https://the-ai-learning-hub.github.io/02-machine-learning-fundamentals/#nao-supervisionada)

| Notebook | Question | Time | Open |
|---|---|---|---|
| [03 · Penguins without labels](03_Penguins_Clustering.ipynb) | Are there hidden groups in the penguin measurements? | 45 min | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/the-ai-learning-hub/02-machine-learning-fundamentals/blob/main/02_unsupervised_learning/03_Penguins_Clustering.ipynb) |

## 🎯 Goals

- Compute **distances** (Euclidean, Manhattan) and understand why the data must be **scaled**.
- Watch **K-Means** work step by step and choose k with the **elbow**, the **silhouette**, **Davies-Bouldin** and **Calinski-Harabasz**.
- Read a **dendrogram** (hierarchical clustering) and find *outliers* with **DBSCAN**.
- Reduce 4 measurements to 2 with **PCA** and interpret the components.
- Compare the models and check them against the true species (Gentoo separates well; Adelie and Chinstrap mix).

🎛️ **Interactive:** k slider, dendrogram cut, DBSCAN eps and min_samples, choice of axes.

## 📋 Prerequisites

The slides for the Unsupervised section. Data: [Palmer Penguins](../data/DATA_DICTIONARY.md#3-palmer-penguins-penguinscsv) (CC0).
