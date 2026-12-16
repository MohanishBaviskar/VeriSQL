cd ~/scratch/VeriSQL

cat << 'EOF' > README.md
# VeriSQL

**Execution-Verified Natural Language to SQL (NL2SQL)** using hybrid schema retrieval, cell-value grounding, read-only AST sandboxing, and execution-feedback post-training.

---

## Motivation & Empirical Baseline Findings

Evaluated **zero-shot `Qwen3-8B`** (`bfloat16`, greedy decoding, full `CREATE TABLE` DDL + BIRD evidence) across all **500 `BIRD Mini-Dev` SQLite queries** (11 multi-table databases up to 199 columns):

- **Baseline 0 Execution Accuracy (`EX`):** **`37.0%` (`185 / 500`)**
  - `simple` (`n=148`): `44.6%` | `moderate` (`n=250`): `36.0%` | `challenging` (`n=102`): `28.4%`
- **Failure Breakdown (`315` failed queries):**
  - **74.6% (`235`) were *silent wrong answers*** -- syntactically valid SQL that ran cleanly on SQLite and returned wrong numbers (e.g., `MAX` instead of `SUM GROUP BY`, `COUNT(DISTINCT)` vs `COUNT(*)`, wrong `'YYYY-MM-DD'` date priors vs `'201201'` strings, or ungrounded category literals).
  - **25.4% (`80`) were execution/guardrail errors** -- `68` `SQL_ERROR` (`no such column`, `no such function: YEAR`), `9` `AST_REJECTED`, `3` `TIMEOUT`.

---

## System Architecture

```text
Question + Evidence
   |
   v
[Stage 1: Hybrid Schema & Literal Grounding]
   |-- Column Cards (SQLite DDL + BIRD CSV descriptions + distinct sample values)
   |-- BM25 + FAISS (multilingual-e5-small) merged via Reciprocal Rank Fusion
   |-- FK 1-hop graph + PK/FK/display/date column preservation
   +-- RapidFuzz + exact DB literal matching
   |
   v
[Stage 2: Post-Trained Small LLM (Next)]
   |-- LoRA SFT on separate BIRD training split
   +-- Execution-Feedback DPO (hard negatives mined via SQLite sandbox)
   |
   v
[Stage 3: Sandboxed Verification & Serving]
   |-- sqlglot AST read-only validation (blocks writes / multi-statements)
   |-- SQLite URI ?mode=ro + 5s progress-handler timeout
   +-- FastAPI + Docker serving (Planned)
