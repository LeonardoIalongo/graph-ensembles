"""Real directed networks from Netzschleuder (https://networks.skewed.de).

Files are downloaded once into a local cache and never stored in the repo.
Each network is reduced to what the fitness model needs: the out-degree and
in-degree of every node, used as fitnesses, and the number of edges.
"""

import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path.home() / ".cache" / "graph-ensembles" / "netzschleuder"
URL = "https://networks.skewed.de/net/{name}/files/{name}.csv.zip"

# Fixed list, ordered by number of nodes (given in the comments).
NETWORKS = [
    "macaques",  # 62
    "residence_hall",  # 217
    "polblogs",  # 1 490
    "bitcoin_alpha",  # 3 783
    "advogato",  # 14 008
    "word_assoc",  # 23 132
    "linux",  # 30 837
    "slashdot_zoo",  # 79 120
]
# Too slow for the exact all-pairs kernel on a CPU; run them on request.
LARGE_NETWORKS = [
    "academia_edu",  # 200 169
    "stanford_web",  # 281 904
    "citeseer",  # 384 413
    "berkstan_web",  # 685 231
    "google_web",  # 916 428
]


def load(name):
    """Return (out-degrees, in-degrees, number of edges) of a network.

    Repeated edges and self-loops are dropped, so the graph is binary.
    """
    path = CACHE / f"{name}.csv.zip"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")  # so a broken download is never used
        urllib.request.urlretrieve(URL.format(name=name), partial)
        partial.rename(path)
    with zipfile.ZipFile(path) as archive, archive.open("edges.csv") as file:
        edges = pd.read_csv(file, usecols=[0, 1], names=["source", "target"], header=0)
    edges = edges[edges.source != edges.target].drop_duplicates()
    num_nodes = edges.to_numpy().max() + 1
    x = np.bincount(edges.source, minlength=num_nodes).astype(float)
    y = np.bincount(edges.target, minlength=num_nodes).astype(float)
    return x, y, len(edges)
