# VeriSQL

**Execution-Verified Natural Language to SQL (NL2SQL)** using hybrid schema retrieval, cell-value grounding, execution-feedback post-training (LoRA SFT + DPO), `sqlglot` AST sandboxing, and `FastAPI` + `Docker` serving.

---

## System Architecture

```mermaid
flowchart TB
    IN["User Question + Evidence + SQLite DB"] --> S1

    subgraph S1["Stage 1: Hybrid Schema & Literal Grounding"]
        direction LR
        CC["Column Cards\nDDL + BIRD CSV + Samples"] --> RRF["BM25 + FAISS (e5-small)\nReciprocal Rank Fusion"]
        RRF --> FK["FK 1-Hop Graph\n+ PK/FK/Name/Date Keep"]
        LIT["Trigram + RapidFuzz\nCell-Value Grounding"] --> PROMPT["Compact Inline DDL Prompt"]
        FK --> PROMPT
    end

    S1 --> S2

    subgraph S2["Stage 2: Post-Trained Small LLM (Qwen3-8B)"]
        direction LR
        SFT["LoRA SFT\n(5,768 BIRD Train Rows)"] --> DPO["Execution-Feedback DPO\n(944 SQLite-Verified Pairs)"]
    end

    S2 --> S3

    subgraph S3["Stage 3: Verified Execution & Serving"]
        direction LR
        VOTE["1-Step Error Repair\nor K=5 Execution Voting"] --> AST["sqlglot AST Guardrail\n+ ?mode=ro 5s Sandbox"]
        AST --> API["FastAPI + Docker\nVerified Result + SQL"]
    end
```

---

## Ablation Results (`BIRD Mini-Dev`, `n=500`, `11` Unseen DBs, `Qwen3-8B`)

| Stage | Overall `EX` | `simple` | `moderate` | `challenging` | Errors (`err`) | `p50` Latency (A100) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline 0** (Zero-Shot, Full DDL) | **37.0%** (185/500) | 44.6% | 36.0% | 28.4% | 80 | — |
| **Stage 1 v1** (Verbose Markdown Cards) | **37.8%** (189/500) | 45.9% | 36.0% | 30.4% | 58 | — |
| **Stage 1.5** (+ Compact DDL & Literals) | **42.2%** (211/500) | 50.7% | 40.8% | 33.3% | 59 | — |
| **Stage 2A** (+ LoRA SFT, 64 Train DBs) | **41.4%** (207/500) | 56.8% | 38.4% | 26.5% | 70 | — |
| **Stage 2B** (+ Execution-Feedback DPO) | **46.6%** (233/500) | 61.5% | 41.6% | 37.3% | 58 | — |
| **Stage 3A** (+ 1-Step Error Repair) | **48.6%** (243/500) | 61.5% | 44.8% | 39.2% | 33 | **3.22 s** |
| **Stage 3B (+ `K=5` Execution Voting)** | **50.4%** (252/500) | **63.5%** | **46.4%** | **41.2%** | **17** | **6.60 s** |

### Key Insights
- **Retrieval (`eval_retrieval.py`):** **98.8% Table Recall** (`494/500`) and **95.8% Column Recall** (`479/500`) across 11 DBs (up to 199 columns), while pruning **37.2%** of columns.
- **Why Execution-Feedback DPO beat SFT:** Cross-entropy SFT improved `simple` queries (`50.7% -> 56.8%`) but regressed on `challenging` (`33.3% -> 26.5%`). Mining **944 execution-verified preference pairs** (`DISTINCT`, `CAST(... AS REAL)`, subquery vs. hallucinated IDs) lifted `EX` to **46.6%** and recovered `challenging` by **+10.8%**.
- **Error Reduction:** Runtime/AST errors fell **78.8%** (`80 -> 17`), with **0 errors** on `california_schools`, `debit_card_specializing`, `european_football_2`, and `financial`.
- **Per-Database Gains (`Baseline 0 -> Stage 3B`):** `debit_card_specializing` (`33.3% -> 66.7%`), `financial` (`25.0% -> 50.0%`), `toxicology` (`30.0% -> 52.5%`), `student_club` (`43.8% -> 64.6%`), `superhero` (`65.4% -> 80.8%`).

---

## Repository Structure

```text
VeriSQL/
├── src/
│   ├── api/main.py            # FastAPI service (/health, /query)
│   ├── eval/
│   │   ├── sandbox.py         # sqlglot AST read-only guard + SQLite ?mode=ro timeout
│   │   └── metrics.py         # Multiset / ORDER BY normalized Execution Accuracy (EX)
│   └── retrieval/
│       └── schema_index.py    # BM25 + FAISS + FK graph + trigram RapidFuzz literal matching
├── scripts/
│   ├── eval_retrieval.py      # 500-query Table/Column Recall benchmark
│   ├── build_sft_data.py      # Disjoint 69-DB BIRD train builder
│   ├── train_sft.py           # LoRA SFT (PEFT / TRL)
│   ├── mine_dpo_pairs.py      # Execution-oracle hard-negative pair miner
│   ├── train_dpo.py           # Execution-Feedback DPO trainer
│   ├── run_stage3.py          # Single-pass + 1-step error repair + latency eval
│   ├── run_stage3_vote.py     # K=5 execution-guided majority voting eval
│   └── pbs/                   # IITD Padum A100 PBS scripts
├── tests/                     # pytest suite (sandbox, retrieval, FastAPI)
├── Dockerfile
└── requirements.txt
```

---

## Quickstart

```bash
# Unit tests (AST guard, EX matching, FastAPI endpoints)
PYTHONPATH=. pytest tests/test_sandbox.py tests/test_api.py -v

# Start FastAPI server (stub or GPU backend)
VERISQL_BACKEND=local uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```
