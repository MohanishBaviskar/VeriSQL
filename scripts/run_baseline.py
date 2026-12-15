import argparse, json, os, re, sqlite3, time
from collections import defaultdict
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.eval.sandbox import execute_readonly
from src.eval.metrics import execution_match

def get_full_ddl(db_path: str) -> str:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    ddls = [
        r[0] for r in conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name!='sqlite_sequence'"
        ).fetchall() if r[0]
    ]
    conn.close()
    return "\n\n".join(ddls)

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
    ap.add_argument("--out", default="outputs/baseline_qwen3_8b_nothink.jsonl")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    data = json.load(open(args.json))
    if args.limit > 0:
        data = data[:args.limit]

    print(f"Loading {args.model} (thinking={args.thinking})...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda").eval()

    ddl_cache = {}
    stats = defaultdict(lambda: {"n": 0, "pass": 0, "wrong": 0, "err": 0, "tokens": 0})

    with open(args.out, "w") as fout:
        for i, ex in enumerate(data):
            db_id = ex["db_id"]
            db_path = f"{args.db_root}/{db_id}/{db_id}.sqlite"
            if db_id not in ddl_cache:
                ddl_cache[db_id] = get_full_ddl(db_path)

            prompt = (
                f"{ddl_cache[db_id]}\n\n"
                f"-- Question: {ex['question']}\n"
                f"-- Evidence: {ex.get('evidence', '')}\n"
                f"Write ONLY a valid SQLite SELECT query."
            )
            messages = [{"role": "user", "content": prompt}]
            try:
                text = tok.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                    enable_thinking=args.thinking,
                )
            except TypeError:
                text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

            inputs = tok(text, return_tensors="pt").to("cuda")
            n_tok = int(inputs["input_ids"].shape[1])
            t0 = time.perf_counter()
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            gen_ms = (time.perf_counter() - t0) * 1000
            raw_out = tok.decode(out[0][n_tok:], skip_special_tokens=True)
            pred_sql = extract_sql(raw_out)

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

            rec = {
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
            }
            fout.write(json.dumps(rec) + "\n")
            if (i + 1) % 25 == 0 or (i + 1) == len(data):
                s = stats["ALL"]
                print(f"[{i+1:3d}/{len(data)}] Running EX: {s['pass']}/{s['n']} ({s['pass']/s['n']:.1%})", flush=True)

    print("\n=== FINAL BREAKDOWN ===", flush=True)
    for k in ["ALL", "simple", "moderate", "challenging"] + sorted(ddl_cache.keys()):
        if k in stats:
            s = stats[k]
            print(f"{k:26s} | n={s['n']:3d} | EX={s['pass']/s['n']:5.1%} | wrong={s['wrong']:3d} | err={s['err']:3d} | avg_tok={s['tokens']/s['n']:.0f}")

if __name__ == "__main__":
    main()
