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
