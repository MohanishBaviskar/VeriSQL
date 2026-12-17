import argparse, gc, json, os, re, time
from collections import defaultdict
import torch
from sentence_transformers import SentenceTransformer
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.eval.sandbox import execute_readonly
from src.eval.metrics import execution_match
from src.retrieval.schema_index import DatabaseIndex, E5_DEFAULT_PATH

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

def extract_sql(txt: str) -> str:
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
    m = re.search(r"```(?:sql)?\s*(.*?)```", txt, flags=re.S | re.I)
    if m:
        txt = m.group(1).strip()
    return txt.rstrip(";").strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="data/mini_dev_data/minidev/MINIDEV/mini_dev_sqlite.json")
    ap.add_argument("--db_root", default="data/mini_dev_data/minidev/MINIDEV/dev_databases")
    ap.add_argument("--model", default="/scratch/scai/mtech/aib262558/models/qwen3-8b")
    ap.add_argument("--embed_model", default=E5_DEFAULT_PATH)
    ap.add_argument("--out", default="outputs/stage1_v2_qwen3_8b_nothink.jsonl")
    ap.add_argument("--top_k", type=int, default=44)
    ap.add_argument("--sft_dir", default="")
    ap.add_argument("--lora_dir", default="")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    data = json.load(open(args.json))

    print(f"Loading embedder {args.embed_model}...", flush=True)
    emb = SentenceTransformer(args.embed_model, device="cpu")
    print(f"Loading {args.model} to CUDA...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, use_kernels=False).to("cuda")
    for ad in (args.sft_dir, args.lora_dir):
        if ad:
            print(f"Merging adapter {ad}...", flush=True)
            model = PeftModel.from_pretrained(model, ad).merge_and_unload()
    model.eval()

    cur_db_id, cur_idx = None, None
    seen_dbs = set()
    stats = defaultdict(lambda: {"n": 0, "pass": 0, "wrong": 0, "err": 0, "tokens": 0})

    with open(args.out, "w") as fout:
        for i, ex in enumerate(data):
            db_id = ex["db_id"]
            db_path = f"{args.db_root}/{db_id}/{db_id}.sqlite"
            if db_id != cur_db_id:
                cur_idx = None
                gc.collect()
                cur_idx = DatabaseIndex(db_path, emb)
                cur_db_id = db_id
                seen_dbs.add(db_id)

            schema_str, ret_cols, matched_vals = cur_idx.retrieve(
                ex["question"], ex.get("evidence", ""), top_k=args.top_k
            )
            hints = ", ".join(f"{c} = {repr(v)}" for c, v in matched_vals)
            prompt = (
                f"{schema_str}\n\n"
                + (f"-- Matched DB values: {hints}\n" if hints else "")
                + f"-- Question: {ex['question']}\n"
                + f"-- Evidence: {ex.get('evidence', '')}\n"
                + "Rules: Write ONLY one valid SQLite SELECT query returning ONLY the requested columns without extra ROUND(). "
                  "For YYYYMM date strings use SUBSTR(col, 1, 4) (never YEAR()). Use CAST(... AS REAL) for division, escape apostrophes as '', and qualify shared columns on joins."
            )
            messages = [{"role": "user", "content": prompt}]
            try:
                text = tok.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

            inputs = tok(text, return_tensors="pt").to("cuda")
            n_tok = int(inputs["input_ids"].shape[1])
            t0 = time.perf_counter()
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
            gen_ms = (time.perf_counter() - t0) * 1000
            pred_sql = extract_sql(tok.decode(out[0][n_tok:], skip_special_tokens=True))

            gold_res = execute_readonly(db_path, ex["SQL"], timeout_s=30.0)
            pred_res = execute_readonly(db_path, pred_sql, timeout_s=5.0)

            passed = (
                gold_res.status == "OK"
                and pred_res.status == "OK"
                and execution_match(gold_res.rows, pred_res.rows, ex["SQL"])
            )
            bucket = "PASS" if passed else ("WRONG_RESULT" if pred_res.status == "OK" else pred_res.status)

            for key in ("ALL", ex.get("difficulty", "unknown"), db_id):
                stats[key]["n"] += 1
                stats[key]["tokens"] += n_tok
                if passed:
                    stats[key]["pass"] += 1
                elif pred_res.status == "OK":
                    stats[key]["wrong"] += 1
                else:
                    stats[key]["err"] += 1

            fout.write(json.dumps({
                "question_id": ex.get("question_id", i),
                "db_id": db_id,
                "difficulty": ex.get("difficulty"),
                "question": ex["question"],
                "gold_sql": ex["SQL"],
                "pred_sql": pred_sql,
                "status": bucket,
                "error": pred_res.error,
                "tokens_in": n_tok,
                "gen_ms": round(gen_ms, 1),
            }) + "\n")
            fout.flush()

            if (i + 1) % 25 == 0 or (i + 1) == len(data):
                s = stats["ALL"]
                print(f"[{i+1:3d}/{len(data)}] Running EX: {s['pass']}/{s['n']} ({s['pass']/s['n']:.1%})", flush=True)

    print("\n=== STAGE 1 FINAL BREAKDOWN ===", flush=True)
    for k in ["ALL", "simple", "moderate", "challenging"] + sorted(seen_dbs):
        if k in stats:
            s = stats[k]
            print(f"{k:26s} | n={s['n']:3d} | EX={s['pass']/s['n']:5.1%} | wrong={s['wrong']:3d} | err={s['err']:3d} | avg_tok={s['tokens']/s['n']:.0f}")

if __name__ == "__main__":
    main()
