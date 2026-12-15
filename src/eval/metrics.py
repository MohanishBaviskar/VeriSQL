from collections import Counter
from typing import Any, List, Tuple

def _norm_val(v: Any) -> Any:
    if isinstance(v, float):
        return round(v, 4)
    return v

def normalize_rows(rows: List[Tuple[Any, ...]]) -> List[Tuple[Any, ...]]:
    return [tuple(_norm_val(c) for c in r) for r in rows]

def execution_match(gold_rows: List[Tuple[Any, ...]], pred_rows: List[Tuple[Any, ...]], gold_sql: str) -> bool:
    g = normalize_rows(gold_rows)
    p = normalize_rows(pred_rows)
    if "order by" in gold_sql.lower():
        return g == p
    return Counter(g) == Counter(p)
