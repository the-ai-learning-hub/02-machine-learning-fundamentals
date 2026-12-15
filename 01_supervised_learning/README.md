# 01 · Supervised learning with CRISP-DM

Two complete projects, from the business problem to choosing the best model: one on **regression** (predicting a number) and one on **classification** (predicting a category). 🏠 [Lesson 02](../README.md) · 📖 [Slides](https://the-ai-learning-hub.github.io/02-machine-learning-fundamentals/#supervisionada)

| Notebook | Question | Time | Open |
|---|---|---|---|
| [01 · House prices](01_House_Prices_Regression.ipynb) | How much is this house worth? Which model predicts it best? | 50 min | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/the-ai-learning-hub/02-machine-learning-fundamentals/blob/main/01_supervised_learning/01_House_Prices_Regression.ipynb) |
| [02 · Titanic survivors](02_Titanic_Classification.ipynb) | Who survived? Which model and which metric are best? | 50 min | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/the-ai-learning-hub/02-machine-learning-fundamentals/blob/main/01_supervised_learning/02_Titanic_Classification.ipynb) |

## 🎯 Goals

- Go through the **CRISP-DM phases** on a real case, with a discussion question in each phase.
- Explore the data, **create new variables** (log of the area, no. of extras, rooms; title from the name, family size, has a cabin…) and measure which ones actually help.
- Split train/test **before** anything else and prepare the data with `Pipeline` + `ColumnTransformer` (no *data leakage*).
- Compare ~10 models with cross-validation: *baseline*, linear, Ridge, Lasso, logistic, kNN, Naive Bayes, SVM, tree, Random Forest, Gradient Boosting and XGBoost.
- See **each model's metrics** (MAE, MSE, RMSE, MAPE, R²; confusion matrix, *accuracy*, *precision*, *recall*, specificity, F1, ROC-AUC and AP). In the evaluation phase, **compare them all in a bar chart** using the formulas from the slides, and choose the ***threshold***.
- **Select the best model** with sound criteria, tune it, evaluate it once on the test set and save it with `joblib`.

🎛️ **Interactive:** price simulator, tree-depth slider, model picker, *threshold* slider and «what if it were you?» on the Titanic.

## 📋 Prerequisites

pandas and charts ([Lesson 01](https://github.com/the-ai-learning-hub/01-python-as-ai-first-steps)), plus the slides for the CRISP-DM, Data, Supervised and Metrics sections.

## Data

[House prices](../data/DATA_DICTIONARY.md#1-house-prices-housingcsv) (Kaggle, 545 houses) and [Titanic](../data/DATA_DICTIONARY.md#2-titanic-titaniccsv) (Kaggle, 891 passengers). Downloaded from the `data-v1` Release on the first run.
