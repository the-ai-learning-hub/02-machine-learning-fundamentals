# Lesson 02 · Machine Learning: fundamentals

**From data to decisions: CRISP-DM, data preparation, supervised learning, unsupervised learning and reinforcement learning, i.e. classical machine learning.** Part of [The AI Learning Hub](https://github.com/the-ai-learning-hub).

📖 **[Open the Lesson 02 slides](https://the-ai-learning-hub.github.io/02-machine-learning-fundamentals/)** · use ← → to change slides, `F` for full screen and `N` for the speaker notes.

This lesson explains what Machine Learning is, how a real project is organised with **CRISP-DM** and how the main families of algorithms work, always with **structured data (tables)**. It has two parts. The **slides** explain each idea with simple visual examples and interactive demos. The **five notebooks** let you run the code, discuss the results and practise with exercises whose solutions are hidden until you open them.

**Prerequisites:** [Lesson 01 · Python: first steps](https://github.com/the-ai-learning-hub/01-python-as-ai-first-steps) (pandas and charts). You don't need advanced maths: every formula is shown with real numbers.

---

## The route

```mermaid
flowchart LR
    A["CRISP-DM<br/>the method"] --> B["01 · Houses<br/>regression"]
    B --> C["02 · Titanic<br/>classification"]
    C --> D["03 · Penguins<br/>clustering and PCA"]
    D --> E["04 · Gridworld<br/>Q-learning and imitation"]
    E --> F["05 · Dino<br/>Q-learning and neuroevolution"]
```

| # | Notebook | The question | Slides | Open | Time |
|---|---|---|---|---|---|
| 01 | [House prices](01_supervised_learning/01_House_Prices_Regression.ipynb) | How much is this house worth? Which model predicts it best? | [#supervisionada](https://the-ai-learning-hub.github.io/02-machine-learning-fundamentals/#supervisionada) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/the-ai-learning-hub/02-machine-learning-fundamentals/blob/main/01_supervised_learning/01_House_Prices_Regression.ipynb) | 50 min |
| 02 | [Titanic survivors](01_supervised_learning/02_Titanic_Classification.ipynb) | Who survived? Which model and which metric are best? | [#metricas](https://the-ai-learning-hub.github.io/02-machine-learning-fundamentals/#metricas) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/the-ai-learning-hub/02-machine-learning-fundamentals/blob/main/01_supervised_learning/02_Titanic_Classification.ipynb) | 50 min |
| 03 | [Penguins without labels](02_unsupervised_learning/03_Penguins_Clustering.ipynb) | Are there hidden groups in the penguin measurements? | [#nao-supervisionada](https://the-ai-learning-hub.github.io/02-machine-learning-fundamentals/#nao-supervisionada) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/the-ai-learning-hub/02-machine-learning-fundamentals/blob/main/02_unsupervised_learning/03_Penguins_Clustering.ipynb) | 45 min |
| 04 | [Gridworld and imitation](03_reinforcement_learning/04_Gridworld_Imitation.ipynb) | Learn from rewards or by copying a teacher? | [#rl](https://the-ai-learning-hub.github.io/02-machine-learning-fundamentals/#rl) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/the-ai-learning-hub/02-machine-learning-fundamentals/blob/main/03_reinforcement_learning/04_Gridworld_Imitation.ipynb) | 40 min |
| 05 | [The dino game](03_reinforcement_learning/05_Dino_Game.ipynb) | How does a dinosaur learn to jump over cacti? | [#rl](https://the-ai-learning-hub.github.io/02-machine-learning-fundamentals/#rl) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/the-ai-learning-hub/02-machine-learning-fundamentals/blob/main/03_reinforcement_learning/05_Dino_Game.ipynb) | 40 min |

### Lesson plan (≈ 7 h 30, two sessions of 3 h 45)

| Session | Block | Slides | Practice |
|---|---|---|---|
| 1 | Opening: what ML is, structured vs unstructured data, timeline, map of ML | 15 min | — |
| 1 | CRISP-DM: where it came from, one phase per slide (the gym example) and the cycle | 15 min | — |
| 1 | Data preparation: types, visualisation, correlations, missing values and imputation, *outliers*, *encoding*, scaling, *feature engineering*, splitting, *leakage*, cross-validation | 40 min | — |
| 1 | Supervised learning: table with a *target*, regression vs classification, MAE/MSE/RMSE/MAPE/R², precision/recall/F1, ROC and PR, *underfitting* vs *overfitting* | 32 min | Notebook 01 · 50 min |
| 1 | Supervised models: linear, Ridge/Lasso, logistic, kNN, Naive Bayes, SVM, trees (Gini, *information gain*), Random Forest, Gradient Boosting, XGBoost, imbalance, hyperparameters | 35 min | Notebook 02 · 50 min |
| 2 | Unsupervised: distances, K-Means, elbow, hierarchical and dendrogram, DBSCAN, silhouette/Davies-Bouldin/Calinski-Harabasz, PCA and rotations | 35 min | Notebook 03 · 45 min |
| 2 | Reinforcement learning: where it is used, the six pieces, the goal (the highest total), explore vs exploit, three ways to learn, Q-learning step by step (notebook → surprise → formula), *reward hacking* with real cases, *imitation learning* and neuroevolution | 40 min | Notebooks 04 and 05 · 40 + 40 min |
| 2 | Ethics: real cases (bias, privacy, manipulation), GDPR and the AI Act · wrap-up and next lessons | 15 min | — |

> 💡 To shorten the lesson, notebook 05 (dino) can be left as homework (saves 40 min).

**Next lessons:** neural networks (from the perceptron to deep learning, with PyTorch and GPU) → text mining → computer vision. This lesson sticks to classical machine learning, with tabular data.

## What you will be able to do

- Organise an ML project with the six phases of **CRISP-DM**, asking the right questions in each one.
- Prepare data without **data leakage**: `Pipeline`, `ColumnTransformer`, train/test split and cross-validation.
- Train and compare a dozen **regression** and **classification** models (from linear regression to XGBoost), read every **metric** and choose the best model for the decision at hand.
- Find structure in unlabelled data with **K-Means**, **hierarchical clustering**, **DBSCAN** and **PCA**, and know how to evaluate the result.
- Train a **Q-learning** agent in a gridworld and in a dino game, recognise *reward hacking* and compare it with **imitation learning** (the class plays and the model copies) and with **neuroevolution**.
- Discuss real cases of bias and privacy and the ethical limits of a model.

## Getting started

You need what you installed in [Lesson 00](https://github.com/the-ai-learning-hub/00-environment-setup): **uv**, **VS Code** (with the Python and Jupyter extensions) and **Git**.

```bash
git clone https://github.com/the-ai-learning-hub/02-machine-learning-fundamentals.git
cd 02-machine-learning-fundamentals
uv sync
code .
```

`uv sync` installs Python 3.12 and every library this lesson needs (numpy, pandas, scikit-learn, XGBoost, matplotlib, seaborn, ipywidgets…) into a local `.venv`, with the exact versions from `uv.lock`.

In VS Code, open a notebook, click **Select Kernel** → **Python Environments** → **.venv** and run the cells in order with `Shift` + `Enter`.

> **Don't want to install anything?** Every notebook has an **Open in Colab** button. The first cell clones this repository into Colab, so the data and the shared code (`src/`) are available automatically.

Each notebook runs from start to finish in about a minute or less on a laptop (timings in the [verification section](#verification)).

## Repository layout

```
02-machine-learning-fundamentals/
├── index.html                    ← slides (GitHub Pages)
├── README.md · LICENSE · .gitignore · .nojekyll
├── pyproject.toml · uv.lock      ← dependencies (uv) for every notebook
├── data/
│   └── DATA_DICTIONARY.md        ← sources, licences and variables (the CSVs come from the data-v1 Release)
├── src/                          ← code shared by the notebooks
│   ├── paths.py · data.py        ← find the project root and load the data
│   ├── style.py                  ← chart style and palette
│   ├── sup_regression.py         ← notebook 01 (features, charts, controls)
│   ├── sup_classification.py     ← notebook 02
│   ├── unsupervised.py           ← notebook 03
│   ├── gridworld.py              ← notebook 04 (world, drawings, playing with buttons)
│   ├── dino.py                   ← notebook 05 (the game and the animations)
│   └── tests/                    ← minimal tests (pytest)
├── 01_supervised_learning/       ← notebooks 01 (houses) and 02 (Titanic)
├── 02_unsupervised_learning/     ← notebook 03 (penguins)
└── 03_reinforcement_learning/    ← notebooks 04 (gridworld) and 05 (dino)
```

Each topic folder has a `README.md` with goals, prerequisites, time and a Colab link.

## How the notebooks work

They were designed for **non-technical learners** and to be run live in class:

1. **🎯 Goals**, duration and **📑 contents**; one cell sets up the environment (local or Colab) and downloads the data.
2. Each step has a short explanation **before** the code and a reading of the result **after** it («What we see»). The supervised notebooks follow the **CRISP-DM** phases.
3. **🎛️ Interactive controls** (sliders, buttons, menus) for the class to play with: *threshold*, price and survival simulators, K-Means k, dendrogram cut, playing the gridworld with buttons, changing the dino's reward…
4. **💬 Discussions** to stop and think as a group and **🧪 Try it** exercises with hidden solutions.
5. **📌 Summary**, **📚 Further reading** and links to the previous and next notebook.

The notebooks are saved **with their outputs**, so they can also be read on GitHub (the interactive controls and animations only work when running in Jupyter, VS Code or Colab).

## Verification

Full run of each notebook after `uv sync` (Windows 11, Python 3.12, Intel i7-13700KF):

| Notebook | Time |
|---|---|
| 01 · Houses | 47 s |
| 02 · Titanic | 32 s |
| 03 · Penguins | 10 s |
| 04 · Gridworld and imitation | 10 s |
| 05 · Dino | 56 s |

```bash
uv run pytest -q                       # tests for the shared code (src/tests)
uv run python -m http.server 8000      # serve the slides at http://localhost:8000
```

## Data

See [`data/DATA_DICTIONARY.md`](data/DATA_DICTIONARY.md). The CSV files (houses, Titanic and penguins) are **not in git**: they are in the [`data-v1` Release](https://github.com/the-ai-learning-hub/02-machine-learning-fundamentals/releases/tag/data-v1) and each notebook downloads them into `data/` the first time it runs. Reinforcement learning uses environments generated in the code itself.

## Further reading

- Chapman, P. et al. (2000). *CRISP-DM 1.0: Step-by-step data mining guide*.
- [scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html) · [Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html) · [Choosing the right estimator](https://scikit-learn.org/stable/machine_learning_map.html)
- Sutton, R. S. & Barto, A. G. (2018). [*Reinforcement Learning: An Introduction*](http://incompleteideas.net/book/the-book-2nd.html), 2nd ed.
- James, G., Witten, D., Hastie, T. & Tibshirani, R. (2023). [*An Introduction to Statistical Learning*](https://www.statlearning.com/) (free).

---

**The AI Learning Hub** · Lesson 02 — Machine Learning: fundamentals · Diogo Freitas & João Francisco Botas · [MIT License](LICENSE). The data belong to their respective sources (see the data dictionary).
