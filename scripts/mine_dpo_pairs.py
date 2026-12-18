import argparse, json, os, re
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.eval.metrics import execution_match
from src.eval.sandbox import execute_readonly

DB_ROOT = "data/bird_train/train/train_databases"
MODEL_DIR = "/scratch/scai/mtech/aib262558/models/qwen3-8b"

def extract_sql(txt: str) -> str:
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
    m = re.search(r"```(?:sql)?\s*(.*?)```", txt, flags=re.S | re.I)
    if m:
        txt = m.group(1).strip()
    return txt.rstrip(";").strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft_jsonl", default="data/processed/bird_train_sft.jsonl")
    ap.add_argument("--sft_lora", default="checkpoints/qwen3_8b_sft")
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--n_samples", type=int, default=6)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.sft_jsonl)][:args.limit]
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    eos = tok.eos_token or "<|im_end|>"
    base = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, use_kernels=False).to("cuda")
    model = PeftModel.from_pretrained(base, args.sft_lora).merge_and_unload().eval()
    pairs = []
    for i, r in enumerate(rows):
        db_path = f"{DB_ROOT}/{r['db_id']}/{r['db_id']}.sqlite"
        g = execute_readonly(db_path, r["gold_sql"], timeout_s=5.0)
        if g.status != "OK":
            continue
        inp = tok(r["prompt"], return_tensors="pt").to("cuda")
        if inp["input_ids"].shape[1] > 2300:
            continue
        with torch.no_grad():
            outs = model.generate(
                **inp, max_new_tokens=200, do_sample=True, temperature=0.8,
                top_p=0.95, num_return_sequences=args.n_samples, pad_token_id=tok.pad_token_id,
            )
        n_in = inp["input_ids"].shape[1]
        wins, soft_neg, hard_neg, seen = [], [], [], set()
        for seq in outs:
            sql = extract_sql(tok.decode(seq[n_in:], skip_special_tokens=True))
            if not sql or sql in seen:
                continue
            seen.add(sql)
            res = execute_readonly(db_path, sql, timeout_s=3.0)
            if res.status == "OK" and execution_match(g.rows, res.rows, r["gold_sql"]):
                wins.append(sql)
            elif res.status == "OK":
                soft_neg.append(sql)
            else:
                hard_neg.append(sql)
        negs = soft_neg + hard_neg
        if wins and negs:
            pairs.append({"prompt": r["prompt"], "chosen": wins[0] + eos, "rejected": negs[0] + eos})
            if len(negs) > 1:
                pairs.append({"prompt": r["prompt"], "chosen": wins[0] + eos, "rejected": negs[1] + eos})
        if (i + 1) % 100 == 0:
            print(f"[{i+1}/{len(rows)}] mined_pairs={len(pairs)}", flush=True)
    split = max(1, int(0.9 * len(pairs)))
    for path, chunk in [("data/processed/bird_dpo_train.jsonl", pairs[:split]), ("data/processed/bird_dpo_val.jsonl", pairs[split:])]:
        with open(path, "w") as f:
            for p in chunk:
                f.write(json.dumps(p) + "\n")
    print(f"Done mining! train_pairs={split}, val_pairs={len(pairs)-split}", flush=True)
    for k, ex in enumerate(pairs[:3], 1):
        print(f"\n--- SAMPLE DPO PAIR {k} ---\nCHOSEN  : {ex['chosen']}\nREJECTED: {ex['rejected']}", flush=True)

if __name__ == "__main__":
    main()
