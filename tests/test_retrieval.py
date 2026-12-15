import os
import pytest
from sentence_transformers import SentenceTransformer
from src.retrieval.schema_index import DatabaseIndex, E5_DEFAULT_PATH

DB_CAL = "data/mini_dev_data/minidev/MINIDEV/dev_databases/california_schools/california_schools.sqlite"

@pytest.mark.skipif(not os.path.exists(DB_CAL) or not os.path.exists(E5_DEFAULT_PATH), reason="Dataset/model not present")
def test_california_schools_retrieval():
    emb = SentenceTransformer(E5_DEFAULT_PATH, device="cpu")
    idx = DatabaseIndex(DB_CAL, emb)
    schema_str, cols, matched = idx.retrieve(
        "State the names and full communication address of high schools in Monterey which has more than 800 free or reduced price meals for ages 15-17?"
    )
    assert "frpm.School Type" in cols
    assert "schools.County" in cols
    assert any("Monterey" in v for _, v in matched)
    assert len(cols) < 89
