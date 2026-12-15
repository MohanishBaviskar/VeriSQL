import json
import sqlglot
from sqlglot import exp
from sentence_transformers import SentenceTransformer
from src.retrieval.schema_index import DatabaseIndex, E5_DEFAULT_PATH

JSON_PATH = "data/mini_dev_data/minidev/MINIDEV/mini_dev_sqlite.json"
DB_ROOT = "data/mini_dev_data/minidev/MINIDEV/dev_databases"

data = json.load(open(JSON_PATH))
emb = SentenceTransformer(E5_DEFAULT_PATH, device="cpu")
indexes = {}

tbl_hits, col_hits, total_cols_kept, total_cols_all = 0, 0, 0, 0
missed_examples = []

for ex in data:
    db_id = ex["db_id"]
    if db_id not in indexes:
        indexes[db_id] = DatabaseIndex(f"{DB_ROOT}/{db_id}/{db_id}.sqlite", emb)
    idx = indexes[db_id]
    _, cols, _ = idx.retrieve(ex["question"], ex.get("evidence", ""))
    total_cols_kept += len(cols)
    total_cols_all += len(idx.cards)

    ret_tables = {c.split(".", 1)[0].lower() for c in cols}
    ret_cols_only = {c.split(".", 1)[1].lower() for c in cols}

    stmt = sqlglot.parse_one(ex["SQL"], read="sqlite")
    gold_tables = {t.name.lower() for t in stmt.find_all(exp.Table) if t.name}
    db_col_names = {c.column.lower() for c in idx.cards}
    gold_cols = {c.name.lower() for c in stmt.find_all(exp.Column) if c.name} & db_col_names

    t_ok = gold_tables.issubset(ret_tables)
    c_ok = gold_cols.issubset(ret_cols_only)
    tbl_hits += int(t_ok)
    col_hits += int(t_ok and c_ok)
    if not (t_ok and c_ok) and len(missed_examples) < 5:
        missed_examples.append((db_id, ex["question"], list(gold_tables - ret_tables), list(gold_cols - ret_cols_only)))

print(f"500-Query Table Recall : {tbl_hits}/{len(data)} ({tbl_hits/len(data):.1%})")
print(f"500-Query Column Recall: {col_hits}/{len(data)} ({col_hits/len(data):.1%})")
print(f"Avg Columns Kept       : {total_cols_kept/len(data):.1f} / {total_cols_all/len(data):.1f} ({1 - total_cols_kept/total_cols_all:.1%} pruned)")
for m in missed_examples:
    print("MISSED:", m)
