"""Load the lesson datasets.

The CSV files live in the GitHub Release ``data-v1`` of this repository (not in git).
The first call downloads the file into ``<repo>/data/`` and later calls read the local copy,
so the notebooks work offline after the first run (and in Google Colab).

* ``Housing.csv``  : 545 houses, price + 12 characteristics (Housing Prices Dataset, Kaggle).
* ``titanic.csv``  : 891 Titanic passengers (Kaggle "Titanic: Machine Learning from Disaster", train set).
* ``penguins.csv`` : 344 Palmer penguins (Gorman, Williams & Fraser 2014; R package palmerpenguins, CC0).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

from src.paths import REPO_URL, data_dir

RELEASE_URL = f"{REPO_URL}/releases/download/data-v1"
FILES = ("Housing.csv", "titanic.csv", "penguins.csv")


def data_path(name: str) -> Path:
    """Return the local path of ``name``, downloading it from the release the first time."""
    if name not in FILES:
        raise ValueError(f"Unknown dataset: {name}. Options: {', '.join(FILES)}")
    path = data_dir() / name
    if not path.exists():
        url = f"{RELEASE_URL}/{name}"
        print(f"Downloading {name} from {url} …")
        request = urllib.request.Request(url, headers={"User-Agent": "ai-learning-hub-lesson"})
        with urllib.request.urlopen(request, timeout=60) as response:
            path.write_bytes(response.read())
    return path


def load_housing() -> pd.DataFrame:
    """House prices: 545 rows × 13 columns (``price`` is the target)."""
    return pd.read_csv(data_path("Housing.csv"))


def load_titanic() -> pd.DataFrame:
    """Titanic passengers: 891 rows × 12 columns (``Survived`` is the target)."""
    return pd.read_csv(data_path("titanic.csv"))


def load_penguins() -> pd.DataFrame:
    """Palmer penguins: 344 rows × 8 columns (``species`` is hidden in the unsupervised notebook)."""
    return pd.read_csv(data_path("penguins.csv"))
