import argparse, gc, json, os, re, time
from collections import Counter, defaultdict
import numpy as np, torch
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.eval.metrics import execution_match, normalize_rows
from src.eval.sandbox import execute_readonly
from src.retrieval.schema_index import DatabaseIndex, E5_DEFAULT_PATH

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

def extract_sql(txt: str) -> str:
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
    m = re.search(r"```(?:sql)?\s*(.*?)```", txt, flags=re.S | re.I)
    return (m.group(1) if m else txt).rstrip(";").strip()

def vote_sql(model, tok, prompt_msg, db_path, n_samples=4):
    text = tok.apply_chat_template([{"role": "user", "content": prompt_msg}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inp = tok(text, return_tensors="pt").to("cuda")
    n_in = int(inp["input_ids"].shape[1])
    with torch.no_grad():
        g_out = model.generate(**inp, max_new_tokens=220, do_sample=False)
        s_outs = model.generate(**inp, max_new_tokens=220, do_sample=True, temperature=0.7, top_p=0.95, num_return_sequences=n_samples, pad_token_id=tok.pad_token_id)
    cands = [extract_sql(tok.decode(g_out[0][n_in:], skip_special_tokens=True))]
    cands += [extract_sql(tok.decode(seq[n_in:], skip_special_tokens=True)) for seq in s_outs]
    buckets = defaultdict(list)  # sig -> [(sql, res)]
    for sql in cands:
        res = execute_readonly(db_path, sql, timeout_s=5.0)
        if res.status == "OK":
            sig = tuple(sorted(Counter(normalize_rows(res.rows)).items(), key=lambda kv: repr(kv[0])))
            buckets[sig].append((sql, res))
    if buckets:
        best_sig = max(buckets.keys(), key=lambda k: (len(buckets[k]), len(k) > 0))
        return buckets[best_sig][0]
    return cands[0], execute_readonly(db_path, cands[0], timeout_s=5.0)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="data/mini_dev_data/minidev/MINIDEV/mini_dev_sqlite.json")
    ap.add_argument("--db_root", default="data/mini_dev_data/minidev/MINIDEV/dev_databases")
    ap.add_argument("--model", default="/scratch/scai/mtech/aib262558/models/qwen3-8b")
    ap.add_argument("--out", default="outputs/stage3_vote5_qwen3_8b.jsonl")
    args = ap.parse_args()

    data = json.load(open(args.json))
    emb = SentenceTransformer(E5_DEFAULT_PATH, device="cpu")
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, use_kernels=False).to("cuda")
    for ad in ("checkpoints/qwen3_8b_sft", "checkpoints/qwen3_8b_dpo"):
        model = PeftModel.from_pretrained(model, ad).merge_and_unload()
    model.eval()

    cur_db, cur_idx, seen_dbs, lats = None, None, set(), []
    stats = defaultdict(lambda: {"n": 0, "pass": 0, "wrong": 0, "err": 0})
    with open(args.out, "w") as fout:
        for i, ex in enumerate(data):
            db_id, db_path = ex["db_id"], f"{args.db_root}/{ex['db_id']}/{ex['db_id']}.sqlite"
            if db_id != cur_db:
                cur_idx = None; gc.collect(); cur_idx = DatabaseIndex(db_path, emb); cur_db = db_id; seen_dbs.add(db_id)
            t0 = time.perf_counter()
            schema_str, _, matched = cur_idx.retrieve(ex["question"], ex.get("evidence", ""), top_k=44)
            hints = ", ".join(f"{c} = {repr(v)}" for c, v in matched)
            prompt = (
                f"{schema_str}\n\n" + (f"-- Matched DB values: {hints}\n" if hints else "")
                + f"-- Question: {ex['question']}\n-- Evidence: {ex.get('evidence', '')}\n"
                + "Rules: Write ONLY one valid SQLite SELECT query returning ONLY the requested columns without extra ROUND(). "
                  "For YYYYMM date strings use SUBSTR(col, 1, 4) (never YEAR()). Use CAST(... AS REAL) for division, escape apostrophes as '', and qualify shared columns on joins."
            )
            sql, pred_res = vote_sql(model, tok, prompt, db_path, n_samples=4)
            lats.append((time.perf_counter() - t0) * 1000)
            gold_res = execute_readonly(db_path, ex["SQL"], timeout_s=30.0)
            passed = gold_res.status == "OK" and pred_res.status == "OK" and execution_match(gold_res.rows, pred_res.rows, ex["SQL"])
            for k in ("ALL", ex.get("difficulty", "unknown"), db_id):
                stats[k]["n"] += 1; stats[k]["pass"] += int(passed)
                if not passed: stats[k]["wrong" if pred_res.status == "OK" else "err"] += 1
            fout.write(json.dumps({"question_id": ex.get("question_id", i), "db_id": db_id, "passed": passed, "sql": sql}) + "\n"); fout.flush()
            if (i + 1) % 25 == 0 or (i + 1) == len(data):
                s = stats["ALL"]; print(f"[{i+1:3d}/{len(data)}] EX={s['pass']}/{s['n']} ({s['pass']/s['n']:.1%})", flush=True)
    print("\n=== STAGE 3 VOTE-5 FINAL BREAKDOWN ===", flush=True)
    for k in ["ALL", "simple", "moderate", "challenging"] + sorted(seen_dbs):
        s = stats[k]; print(f"{k:26s} | n={s['n']:3d} | EX={s['pass']/s['n']:5.1%} | wrong={s['wrong']:3d} | err={s['err']:3d}")
    print(f"Total latency | p50={np.percentile(lats, 50):.1f} ms | p95={np.percentile(lats, 95):.1f} ms", flush=True)

if __name__ == "__main__":
    main()
