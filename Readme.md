# VeriSQL

**Execution-Verified Natural Language to SQL (NL2SQL)** using hybrid schema retrieval, cell-value grounding, read-only AST sandboxing, and execution-feedback post-training.

---

## System Architecture

```mermaid
flowchart TB
    IN["User Question + Evidence + SQLite DB"] --> S1

    subgraph S1["Stage 1: Hybrid Schema & Literal Grounding"]
        direction LR
        CC["Column Cards\nDDL + BIRD CSV + Samples"] --> RRF["BM25 + FAISS (e5-small)\nReciprocal Rank Fusion"]
        RRF --> FK["FK 1-Hop Graph\n+ PK/FK/Name/Date Keep"]
        LIT["Exact + RapidFuzz\nCell-Value Grounding"] --> PROMPT["Compact Inline DDL Prompt"]
        FK --> PROMPT
    end

    S1 --> S2

    subgraph S2["Stage 2: Post-Trained Small LLM (8B)"]
        direction LR
        SFT["LoRA SFT\n(BIRD Train Split)"] --> DPO["Execution-Feedback DPO\n(SQLite Hard Negatives)"]
    end

    S2 --> S3

    subgraph S3["Stage 3: Sandboxed Verification & Serving"]
        direction LR
        AST["sqlglot AST Guardrail\n(Read-Only Check)"] --> RO["SQLite URI ?mode=ro\n5s Timeout Sandbox"]
        RO --> API["FastAPI + Docker\nVerified Result + SQL"]
    end
```

---

## Motivation & Empirical Baseline Findings

Evaluated **zero-shot `Qwen3-8B`** (`bfloat16`, greedy decoding, full `CREATE TABLE` DDL + BIRD evidence) across all **500 `BIRD Mini-Dev` SQLite queries** (11 multi-table databases up to 199 columns):

- **Baseline 0 Execution Accuracy (`EX`):** **`37.0%` (`185 / 500`)**
  - `simple` (`n=148`): `44.6%` | `moderate` (`n=250`): `36.0%` | `challenging` (`n=102`): `28.4%`
- **Failure Breakdown (`315` failed queries):**
  - **74.6% (`235`) were *silent wrong answers*** — syntactically valid SQL that ran cleanly on SQLite and returned wrong numbers (e.g., `MAX` instead of `SUM GROUP BY`, `COUNT(DISTINCT)` vs `COUNT(*)`, wrong `'YYYY-MM-DD'` date priors vs `'201201'` strings, or ungrounded category literals).
  - **25.4% (`80`) were execution/guardrail errors** — `68` `SQL_ERROR` (`no such column`, `no such function: YEAR`), `9` `AST_REJECTED`, `3` `TIMEOUT`.

---

## Ablation Results (`BIRD Mini-Dev`, `n=500`, `Qwen3-8B`)

| Stage | Scope | Table Recall | Col Recall | Overall `EX` | Avg Input Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Baseline 0** (`Qwen3-8B` zero-shot, full DDL) | 500 queries (11 DBs) | — | — | **37.0%** | 915 |
| **Stage 1 v1** (Verbose Markdown Cards) | 500 queries (11 DBs) | **98.8%** | **94.8%** | **37.8%** | 2,217 |
| **Stage 1.5** (Compact Inline DDL + Literal Grounding) | 500 queries (11 DBs) | **98.8%** | **95.8%** | **42.2%** | 1,633 |
| **Stage 2** (`LoRA SFT + Execution-Feedback DPO`) | Held-out `mini_dev` | — | — | *In Progress* | — |

Key per-database Stage 1.5 gains over Baseline 0: `toxicology` (`30.0% -> 45.0%`), `financial` (`25.0% -> 37.5%`), `california_schools` (`20.0% -> 30.0%`), `european_football_2` (`47.1% -> 54.9%`), `card_games` (`28.8% -> 36.5%`), `superhero` (`65.4% -> 73.1%`).

---

## Repository Structure

```text
VeriSQL/
├── src/
│   ├── eval/
│   │   ├── sandbox.py        # sqlglot AST read-only guard + SQLite URI timeout runner
│   │   └── metrics.py        # Multiset / ORDER BY normalized Execution Accuracy (EX)
│   └── retrieval/
│       └── schema_index.py   # BM25 + FAISS + FK graph + RapidFuzz literal grounding
├── scripts/
│   ├── eval_retrieval.py     # 500-query Table/Column Recall evaluator
│   ├── run_baseline.py       # Zero-shot full-DDL 500-query benchmark
│   ├── run_stage1.py         # Grounded Stage-1 500-query benchmark
│   └── pbs/                  # IITD Padum A100 PBS job scripts
└── tests/
    ├── test_sandbox.py
    └── test_retrieval.py
```

---

## Quickstart

```bash
# Run unit tests (AST safety, EX normalization, schema retrieval)
PYTHONPATH=. pytest -v

# Measure 500-query retrieval recall on CPU
PYTHONPATH=. python scripts/eval_retrieval.py

# Submit 500-query GPU evaluation on PBS (A100)
qsub scripts/pbs/run_stage1.pbs
```
