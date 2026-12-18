import argparse, gc, json, os, re, time
from collections import defaultdict
import numpy as np
import torch
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.eval.metrics import execution_match
from src.eval.sandbox import execute_readonly
from src.retrieval.schema_index import DatabaseIndex, E5_DEFAULT_PATH

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

def extract_sql(txt: str) -> str:
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
    m = re.search(r"```(?:sql)?\s*(.*?)```", txt, flags=re.S | re.I)
    if m:
        txt = m.group(1).strip()
    return txt.rstrip(";").strip()

def gen_sql(model, tok, messages, max_new=256):
    try:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inp = tok(text, return_tensors="pt").to("cuda")
    n_tok = int(inp["input_ids"].shape[1])
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=max_new, do_sample=False)
    return extract_sql(tok.decode(out[0][n_tok:], skip_special_tokens=True)), n_tok
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="data/mini_dev_data/minidev/MINIDEV/mini_dev_sqlite.json")
    ap.add_argument("--db_root", default="data/mini_dev_data/minidev/MINIDEV/dev_databases")
    ap.add_argument("--model", default="/scratch/scai/mtech/aib262558/models/qwen3-8b")
    ap.add_argument("--sft_dir", default="checkpoints/qwen3_8b_sft")
    ap.add_argument("--lora_dir", default="checkpoints/qwen3_8b_dpo")
    ap.add_argument("--out", default="outputs/stage3_repair_qwen3_8b.jsonl")
    args = ap.parse_args()

    data = json.load(open(args.json))
    emb = SentenceTransformer(E5_DEFAULT_PATH, device="cpu")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, use_kernels=False).to("cuda")
    for ad in (args.sft_dir, args.lora_dir):
        if ad:
            model = PeftModel.from_pretrained(model, ad).merge_and_unload()
    model.eval()

    cur_db, cur_idx, seen_dbs = None, None, set()
    stats = defaultdict(lambda: {"n": 0, "pass": 0, "wrong": 0, "err": 0, "repaired": 0})
    lats = {"ret": [], "llm": [], "exec": [], "tot": []}

    with open(args.out, "w") as fout:
        for i, ex in enumerate(data):
            db_id, db_path = ex["db_id"], f"{args.db_root}/{ex['db_id']}/{ex['db_id']}.sqlite"
            if db_id != cur_db:
                cur_idx = None; gc.collect()
                cur_idx = DatabaseIndex(db_path, emb); cur_db = db_id; seen_dbs.add(db_id)

            t0 = time.perf_counter()
            schema_str, _, matched = cur_idx.retrieve(ex["question"], ex.get("evidence", ""), top_k=44)
            t1 = time.perf_counter()
            hints = ", ".join(f"{c} = {repr(v)}" for c, v in matched)
            user_msg = (
                f"{schema_str}\n\n" + (f"-- Matched DB values: {hints}\n" if hints else "")
                + f"-- Question: {ex['question']}\n-- Evidence: {ex.get('evidence', '')}\n"
                + "Rules: Write ONLY one valid SQLite SELECT query returning ONLY the requested columns without extra ROUND(). "
                  "For YYYYMM date strings use SUBSTR(col, 1, 4) (never YEAR()). Use CAST(... AS REAL) for division, escape apostrophes as '', and qualify shared columns on joins."
            )
            msgs = [{"role": "user", "content": user_msg}]
            pred_sql, n_tok = gen_sql(model, tok, msgs)
            t2 = time.perf_counter()
            pred_res = execute_readonly(db_path, pred_sql, timeout_s=5.0)
            did_repair = False
            if pred_res.status != "OK":
                did_repair = True
                msgs += [
                    {"role": "assistant", "content": pred_sql},
                    {"role": "user", "content": f"Execution failed with error: {pred_res.error}\nFix the query and output ONLY one valid SQLite SELECT query."},
                ]
                pred_sql, _ = gen_sql(model, tok, msgs)
                pred_res = execute_readonly(db_path, pred_sql, timeout_s=5.0)
            t3 = time.perf_counter()
            gold_res = execute_readonly(db_path, ex["SQL"], timeout_s=30.0)
            passed = gold_res.status == "OK" and pred_res.status == "OK" and execution_match(gold_res.rows, pred_res.rows, ex["SQL"])

            lats["ret"].append((t1 - t0) * 1000); lats["llm"].append((t2 - t1) * 1000)
            lats["exec"].append((t3 - t2) * 1000); lats["tot"].append((t3 - t0) * 1000)
            for k in ("ALL", ex.get("difficulty", "unknown"), db_id):
                stats[k]["n"] += 1
                stats[k]["pass"] += int(passed)
                stats[k]["repaired"] += int(passed and did_repair)
                if not passed:
                    stats[k]["wrong" if pred_res.status == "OK" else "err"] += 1
            fout.write(json.dumps({"question_id": ex.get("question_id", i), "db_id": db_id, "passed": passed, "repaired": did_repair, "status": "PASS" if passed else ("WRONG_RESULT" if pred_res.status == "OK" else pred_res.status), "pred_sql": pred_sql}) + "\n")
            fout.flush()
            if (i + 1) % 25 == 0 or (i + 1) == len(data):
                s = stats["ALL"]
                print(f"[{i+1:3d}/{len(data)}] EX={s['pass']}/{s['n']} ({s['pass']/s['n']:.1%}) | repaired_pass={s['repaired']}", flush=True)

    print("\n=== STAGE 3 FINAL BREAKDOWN ===", flush=True)
    for k in ["ALL", "simple", "moderate", "challenging"] + sorted(seen_dbs):
        s = stats[k]
        print(f"{k:26s} | n={s['n']:3d} | EX={s['pass']/s['n']:5.1%} | wrong={s['wrong']:3d} | err={s['err']:3d} | repaired={s['repaired']:2d}")
    print("\n=== LATENCY (ms) ===", flush=True)
    for k, arr in lats.items():
        print(f"{k:6s} | p50={np.percentile(arr, 50):6.1f} ms | p95={np.percentile(arr, 95):6.1f} ms")

if __name__ == "__main__":
    main()
