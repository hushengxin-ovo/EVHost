import numpy as np
from pathlib import Path

from evhost.models import FusionClassifier
from evhost.utils import read_metadata_table
from scripts.predict_host import load_embeddings_and_features


def test_model_forward_cpu():
    model = FusionClassifier().eval()
    with __import__("torch").no_grad():
        out = model(__import__("torch").zeros(2, 1920), __import__("torch").zeros(2, 256), __import__("torch").zeros(2, 147))
    assert tuple(out.shape) == (2,)


def test_fixture_shapes_and_id_matching():
    root = Path(__file__).parents[1]
    emb = np.load(root / "data/test_embeddings.npz")
    feat = np.load(root / "data/test_features.npz")
    assert emb["embeddings"].shape == (209, 1920)
    assert feat["cpb"].shape == (209, 256)
    ids = [str(x) for x in emb["ids"][:3]]
    e, c, n, matched = load_embeddings_and_features(ids, root / "data/test_embeddings.npz", root / "data/test_features.npz")
    assert matched == ids
    assert e.shape == (3, 1920) and c.shape == (3, 256) and n.shape == (3, 147)


def test_test_metadata_csv_is_readable():
    root = Path(__file__).parents[1]
    df = read_metadata_table(root / "data/test_metadata.csv")
    assert df.shape[1] > 1
    assert len(df) > 0
