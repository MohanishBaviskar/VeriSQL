import os, re, time
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.eval.sandbox import execute_readonly
from src.retrieval.schema_index import DatabaseIndex, E5_DEFAULT_PATH

app = FastAPI(title="VeriSQL API", version="1.0.0")
DB_ROOT = os.getenv("VERISQL_DB_ROOT", "data/mini_dev_data/minidev/MINIDEV/dev_databases")
BACKEND = os.getenv("VERISQL_BACKEND", "local")  # "local" or "stub"
_CACHE: Dict[str, Any] = {"embedder": None, "indexes": {}, "llm": None}

class QueryRequest(BaseModel):
    db_id: str
    question: str
    evidence: str = ""
    repair: bool = True

class QueryResponse(BaseModel):
    db_id: str
    sql: str
    status: str
    repaired: bool
    rows: List[List[Any]]
    retrieved_columns: List[str]
    matched_literals: List[List[str]]
    error: Optional[str] = None
    latency_ms: Dict[str, float]
def _get_index(db_id: str) -> DatabaseIndex:
    db_path = os.path.join(DB_ROOT, db_id, f"{db_id}.sqlite")
    if not os.path.exists(db_path):
        raise HTTPException(status_code=404, detail=f"Database '{db_id}' not found")
    if db_id not in _CACHE["indexes"]:
        if _CACHE["embedder"] is None:
            from sentence_transformers import SentenceTransformer
            _CACHE["embedder"] = SentenceTransformer(os.getenv("VERISQL_E5", E5_DEFAULT_PATH), device="cpu")
        _CACHE["indexes"][db_id] = DatabaseIndex(db_path, _CACHE["embedder"])
    return _CACHE["indexes"][db_id]

def _generate_sql(messages: List[Dict[str, str]]) -> str:
    if BACKEND == "stub":
        return os.getenv("VERISQL_STUB_SQL", "SELECT 1")
    if _CACHE["llm"] is None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        m_dir = os.getenv("VERISQL_MODEL", "/scratch/scai/mtech/aib262558/models/qwen3-8b")
        tok = AutoTokenizer.from_pretrained(m_dir)
        model = AutoModelForCausalLM.from_pretrained(m_dir, dtype=torch.bfloat16, use_kernels=False).to("cuda")
        for ad in (os.getenv("VERISQL_SFT", "checkpoints/qwen3_8b_sft"), os.getenv("VERISQL_DPO", "checkpoints/qwen3_8b_dpo")):
            if ad and os.path.isdir(ad):
                model = PeftModel.from_pretrained(model, ad).merge_and_unload()
        _CACHE["llm"] = (tok, model.eval())
    tok, model = _CACHE["llm"]
    import torch
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inp = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=256, do_sample=False)
    raw = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    m = re.search(r"```(?:sql)?\s*(.*?)```", raw, flags=re.S | re.I)
    return (m.group(1) if m else raw).rstrip(";").strip()
@app.get("/health")
def health():
    dbs = sorted(d for d in os.listdir(DB_ROOT) if os.path.exists(os.path.join(DB_ROOT, d, f"{d}.sqlite"))) if os.path.isdir(DB_ROOT) else []
    return {"status": "ok", "backend": BACKEND, "databases": dbs}

@app.post("/query", response_model=QueryResponse)
def query_db(req: QueryRequest):
    t0 = time.perf_counter()
    idx = _get_index(req.db_id)
    schema_str, cols, matched = idx.retrieve(req.question, req.evidence, top_k=44)
    t1 = time.perf_counter()
    hints = ", ".join(f"{c} = {repr(v)}" for c, v in matched)
    prompt = (
        f"{schema_str}\n\n" + (f"-- Matched DB values: {hints}\n" if hints else "")
        + f"-- Question: {req.question}\n-- Evidence: {req.evidence}\n"
        + "Rules: Write ONLY one valid SQLite SELECT query returning ONLY the requested columns without extra ROUND(). "
          "For YYYYMM date strings use SUBSTR(col, 1, 4) (never YEAR()). Use CAST(... AS REAL) for division, escape apostrophes as '', and qualify shared columns on joins."
    )
    msgs = [{"role": "user", "content": prompt}]
    sql = _generate_sql(msgs)
    t2 = time.perf_counter()
    res = execute_readonly(idx.db_path, sql, timeout_s=5.0)
    repaired = False
    if req.repair and res.status != "OK" and BACKEND != "stub":
        repaired = True
        msgs += [{"role": "assistant", "content": sql}, {"role": "user", "content": f"Execution failed: {res.error}\nFix ONLY the error and output one valid SQLite SELECT query."}]
        sql = _generate_sql(msgs)
        res = execute_readonly(idx.db_path, sql, timeout_s=5.0)
    t3 = time.perf_counter()
    return QueryResponse(
        db_id=req.db_id, sql=sql, status=res.status, repaired=repaired,
        rows=[list(r) for r in (res.rows or [])[:50]],
        retrieved_columns=cols, matched_literals=[[c, v] for c, v in matched],
        error=res.error,
        latency_ms={"retrieval": round((t1-t0)*1000, 1), "llm": round((t2-t1)*1000, 1), "exec": round((t3-t2)*1000, 1), "total": round((t3-t0)*1000, 1)},
    )
