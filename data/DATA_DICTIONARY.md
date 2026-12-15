# 📚 Data dictionary · Lesson 02

The CSV files are **not in git**: they live in the [GitHub Release `data-v1`](https://github.com/the-ai-learning-hub/02-machine-learning-fundamentals/releases/tag/data-v1). The first time a notebook asks for them, `src/data.py` downloads them into this folder (`data/`); from then on it reads the local copy.

| Dataset | Notebook | Rows × columns | How it is loaded |
|---|---|---|---|
| House prices (`Housing.csv`) | 01 | 545 × 13 | `src.data.load_housing()` |
| Titanic (`titanic.csv`) | 02 | 891 × 12 | `src.data.load_titanic()` |
| Palmer Penguins (`penguins.csv`) | 03 | 344 × 8 | `src.data.load_penguins()` |
| Gridworld | 04 | 5 × 6 cells | `src.gridworld` (defined in code) |
| Dino game | 05 | — | `src.dino` (our own simulation) |

---

## 1. House prices (`Housing.csv`)

- **Source:** [*Housing Prices Dataset*](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset) (Kaggle, user *yasserh*). The exact origin and the currency of the prices are not documented, so the notebooks talk about «price» (in millions, M) rather than a currency.
- **Target:** `price` (a number → **regression**).
- In notebook 01, `src.sup_regression.load_houses()` renames the columns to readable names (`mainroad` → `main_road`, `furnishingstatus` → `furnishing`…); the values stay the same.

| Column | Meaning | Type |
|---|---|---|
| `price` | Sale price (target) | number |
| `area` | Plot area (ft²) | number |
| `bedrooms` | No. of bedrooms | count |
| `bathrooms` | No. of bathrooms | count |
| `stories` | No. of storeys | count |
| `mainroad` | Faces a main road? | yes/no |
| `guestroom` | Has a guest room? | yes/no |
| `basement` | Has a basement? | yes/no |
| `hotwaterheating` | Has water heating? | yes/no |
| `airconditioning` | Has air conditioning? | yes/no |
| `parking` | No. of parking spaces | count |
| `prefarea` | In a preferred area? | yes/no |
| `furnishingstatus` | furnished, semi-furnished or unfurnished | category |

## 2. Titanic (`titanic.csv`)

- **Source:** the [*Titanic: Machine Learning from Disaster*](https://www.kaggle.com/competitions/titanic) competition (Kaggle), training set (891 of the 2,224 passengers and crew).
- **Target:** `Survived` (0 = no, 1 = yes → **classification**). 549 did not survive (61.6 %), 342 survived (38.4 %).

| Column | Meaning |
|---|---|
| `PassengerId` | Identifier (not used by the model) |
| `Survived` | Survived? (target) |
| `Pclass` | Ticket class: 1st, 2nd, 3rd |
| `Name` | Name (we extract the title from it: Mr, Mrs, Miss, Master…) |
| `Sex` | Gender |
| `Age` | Age (has missing values) |
| `SibSp` | No. of siblings/spouses on board |
| `Parch` | No. of parents/children on board |
| `Ticket` | Ticket number |
| `Fare` | Fare paid (pounds) |
| `Cabin` | Cabin (≈ 77 % missing) |
| `Embarked` | Port of embarkation: C = Cherbourg, Q = Queenstown, S = Southampton |

## 3. Palmer Penguins (`penguins.csv`)

- **Source:** Gorman, K. B., Williams, T. D. & Fraser, W. R. (2014). *Ecological sexual dimorphism and environmental variability within a community of Antarctic penguins (genus Pygoscelis)*. PLoS ONE 9(3): e90081. Distributed in the R package [palmerpenguins](https://allisonhorst.github.io/palmerpenguins/) (Horst, Hill & Gorman), **CC0** licence.
- **Use:** **unsupervised** learning. The `species` column stays hidden until the end of notebook 03, to check the groups that were found.

| Column | Meaning |
|---|---|
| `species` | Species: Adelie, Chinstrap, Gentoo (hidden) |
| `island` | Island of the Palmer archipelago (Antarctica) |
| `bill_length_mm` | Bill length (mm) |
| `bill_depth_mm` | Bill depth (mm) |
| `flipper_length_mm` | Flipper length (mm) |
| `body_mass_g` | Body mass (g) |
| `sex` | Sex (has missing values) |
| `year` | Year of measurement (2007–2009) |
