import os, torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

MODEL_DIR = "/scratch/scai/mtech/aib262558/models/qwen3-8b"
OUT_DIR = "checkpoints/qwen3_8b_sft"

def main():
    ds = load_dataset("json", data_files={
        "train": "data/processed/bird_train_sft.jsonl",
        "validation": "data/processed/bird_val_sft.jsonl",
    })
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, use_kernels=False)
    model.use_kernels = False
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    args = SFTConfig(
        output_dir=OUT_DIR,
        num_train_epochs=2,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_steps=25,
        bf16=True,
        gradient_checkpointing=True,
        max_length=2560,
        completion_only_loss=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,
        load_best_model_at_end=True,
        report_to="none",
    )
    trainer = SFTTrainer(
        model=model, args=args, processing_class=tok, peft_config=lora_cfg,
        train_dataset=ds["train"], eval_dataset=ds["validation"],
    )
    trainer.train()
    trainer.save_model(OUT_DIR)
    tok.save_pretrained(OUT_DIR)
    print("Saved SFT adapter to", OUT_DIR, flush=True)

if __name__ == "__main__":
    main()
