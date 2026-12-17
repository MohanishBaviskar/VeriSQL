import gc, json, os, random, time, time
from collections import defaultdict
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer
from src.eval.sandbox import execute_readonly
from src.retrieval.schema_index import DatabaseIndex, E5_DEFAULT_PATH

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
DB_ROOT = "data/bird_train/train/train_databases"
MODEL_DIR = "/scratch/scai/mtech/aib262558/models/qwen3-8b"

def format_prompt(tok, schema_str, matched_vals, question, evidence):
    hints = ", ".join(f"{c} = {repr(v)}" for c, v in matched_vals)
    user_msg = (
        f"{schema_str}\n\n"
        + (f"-- Matched DB values: {hints}\n" if hints else "")
        + f"-- Question: {question}\n"
        + f"-- Evidence: {evidence or ''}\n"
        + "Rules: Write ONLY one valid SQLite SELECT query returning ONLY the requested columns without extra ROUND(). "
          "For YYYYMM date strings use SUBSTR(col, 1, 4) (never YEAR()). Use CAST(... AS REAL) for division, escape apostrophes as '', and qualify shared columns on joins."
    )
    return tok.apply_chat_template(
        [{"role": "user", "content": user_msg}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )

def main():
    os.makedirs("data/processed", exist_ok=True)
    by_db = defaultdict(list)
    for line in open("data/bird_train/bird23_train_filtered.jsonl"):
        row = json.loads(line)
        by_db[row["db_id"]].append(row)

    emb = SentenceTransformer(E5_DEFAULT_PATH, device="cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    eos = tok.eos_token or "<|im_end|>"
    all_dbs = sorted(by_db.keys())
    val_dbs = set(all_dbs[-5:])
    train_rows, val_rows, skipped = [], [], 0

    for d_i, db_id in enumerate(all_dbs, 1):
        db_path = f"{DB_ROOT}/{db_id}/{db_id}.sqlite"
        t0 = time.time()
        t0 = time.time()
        idx = DatabaseIndex(db_path, emb)
        for ex in by_db[db_id]:
            gold_sql = ex["SQL"].strip().rstrip(";")
            if not gold_sql:
                skipped += 1
                continue
            schema_str, _, matched_vals = idx.retrieve(ex["question"], ex.get("evidence") or "", top_k=44)
            rec = {
                "db_id": db_id, "question": ex["question"], "gold_sql": gold_sql,
                "prompt": format_prompt(tok, schema_str, matched_vals, ex["question"], ex.get("evidence") or ""),
                "completion": gold_sql + eos,
            }
            (val_rows if db_id in val_dbs else train_rows).append(rec)
        del idx
        gc.collect()
        if True:
            print(f"[{d_i}/{len(all_dbs)}] {db_id} ({len(by_db[db_id])}q) in {time.time()-t0:.1f}s | train={len(train_rows)} val={len(val_rows)}", flush=True)

    random.Random(42).shuffle(train_rows)
    for path, rows in [("data/processed/bird_train_sft.jsonl", train_rows), ("data/processed/bird_val_sft.jsonl", val_rows)]:
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print(f"Done! Saved train={len(train_rows)}, val={len(val_rows)}, skipped={skipped}", flush=True)

if __name__ == "__main__":
    main()
