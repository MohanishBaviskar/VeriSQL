import csv
import glob
import os
import re
import sqlite3
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from rapidfuzz import fuzz, process, utils
from sentence_transformers import SentenceTransformer

E5_DEFAULT_PATH = "/scratch/scai/mtech/aib262558/models/multilingual-e5-small"
STOPWORDS = {
    "what", "which", "where", "when", "who", "whom", "whose", "with", "from",
    "that", "this", "these", "those", "have", "more", "than", "less", "many",
    "much", "name", "names", "list", "give", "state", "show", "find", "total",
    "average", "count", "number", "high", "free", "price", "full", "year",
}


@dataclass
class ColumnCard:
    table: str
    column: str
    col_type: str
    is_pk: bool
    fk_targets: List[str] = field(default_factory=list)
    human_name: str = ""
    meaning: str = ""
    samples: List[str] = field(default_factory=list)

    @property
    def full_name(self) -> str:
        return f"{self.table}.{self.column}"

    def search_text(self) -> str:
        parts = [self.table, self.column, self.human_name]
        if self.meaning:
            parts.append(self.meaning.split("; values:")[0][:100])
        short_samples = [x for x in self.samples[:3] if len(x) <= 30]
        if short_samples:
            parts.append(" ".join(short_samples))
        return " | ".join(p for p in parts if p)

    def ddl_line(self, is_last: bool) -> str:
        qcol = f"`{self.column}`" if re.search(r"[^a-zA-Z0-9_]", self.column) else self.column
        parts = [f"  {qcol} {self.col_type or 'TEXT'}"]
        if self.is_pk:
            parts.append("PRIMARY KEY")
        comma = "" if is_last else ","
        hints = []
        if self.fk_targets:
            hints.append("FK->" + ",".join(self.fk_targets))
        if self.human_name:
            hints.append(self.human_name[:50])
        elif self.meaning:
            hints.append(self.meaning[:60])
        if self.samples:
            vals = ", ".join(repr(s) for s in self.samples[:2])
            hints.append(f"e.g. {vals}")
        comment = f"  -- {' | '.join(hints)}" if hints else ""
        return " ".join(parts) + comma + comment


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _load_csv_descriptions(db_dir: str) -> Dict[Tuple[str, str], Tuple[str, str]]:
    desc_dir = os.path.join(db_dir, "database_description")
    out: Dict[Tuple[str, str], Tuple[str, str]] = {}
    if not os.path.isdir(desc_dir):
        return out
    for path in glob.glob(os.path.join(desc_dir, "*.csv")):
        table = os.path.splitext(os.path.basename(path))[0].lower()
        with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                orig = (row.get("original_column_name") or "").strip()
                if not orig:
                    continue
                parts = []
                cname = (row.get("column_name") or "").strip()
                cdesc = re.sub(r"\s+", " ", (row.get("column_description") or "")).strip()
                vdesc = re.sub(r"\s+", " ", (row.get("value_description") or "")).strip()
                hname = cname if cname and cname.lower() != orig.lower() else ""
                if hname:
                    parts.append(hname)
                if cdesc and cdesc.lower() not in (orig.lower(), cname.lower()):
                    parts.append(cdesc[:80])
                if vdesc and vdesc.lower() != "unuseful":
                    parts.append(f"values: {vdesc[:70]}")
                out[(table, orig.lower())] = (hname, "; ".join(parts))
    return out


class DatabaseIndex:
    """Offline index for one SQLite database: schema cards, BM25, FAISS, FK graph, and string literals."""

    def __init__(self, db_path: str, embedder: SentenceTransformer):
        self.db_path = db_path
        self.embedder = embedder
        self.db_dir = os.path.dirname(db_path)
        self.cards: List[ColumnCard] = []
        self.fk_edges: Dict[str, Set[str]] = {}
        self.pk_fk_cols: Set[str] = set()
        self.literals: List[Tuple[str, str]] = []
        self._build()

    def _build(self) -> None:
        descs = _load_csv_descriptions(self.db_dir)
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        tables = [
            r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name!='sqlite_sequence'"
            ).fetchall()
        ]
        for tbl in tables:
            self.fk_edges.setdefault(tbl, set())
            fk_map: Dict[str, List[str]] = {}
            for row in conn.execute(f'PRAGMA foreign_key_list("{tbl}")').fetchall():
                ref_tbl, from_col, to_col = row[2], row[3], row[4]
                fk_map.setdefault(from_col, []).append(f"{ref_tbl}.{to_col}")
                self.fk_edges.setdefault(ref_tbl, set()).add(tbl)
                self.fk_edges[tbl].add(ref_tbl)
                self.pk_fk_cols.add(f"{tbl}.{from_col}")
                self.pk_fk_cols.add(f"{ref_tbl}.{to_col}")

            cols = conn.execute(f'PRAGMA table_info("{tbl}")').fetchall()
            for _, col, ctype, _, _, pk in cols:
                is_pk = bool(pk)
                if is_pk or any(k in col.lower() for k in ("name", "title", "date", "year")):
                    self.pk_fk_cols.add(f"{tbl}.{col}")
                hname, meaning = descs.get((tbl.lower(), col.lower()), ("", ""))
                samples = []
                try:
                    rows = conn.execute(
                        f'SELECT DISTINCT "{col}" FROM (SELECT "{col}" FROM "{tbl}" LIMIT 5000) WHERE "{col}" IS NOT NULL LIMIT 3'
                    ).fetchall()
                    samples = [str(r[0])[:30] for r in rows]
                except Exception:
                    pass

                col_low = col.lower()
                skip_lit = any(k in col_low for k in ("email", "website", "phone", "ext", "lname", "fname", "url"))
                if not skip_lit and ("TEXT" in (ctype or "").upper() or any(not s.replace(".", "", 1).isdigit() for s in samples)):
                    try:
                        vals = conn.execute(
                            f'SELECT DISTINCT "{col}" FROM (SELECT "{col}" FROM "{tbl}" LIMIT 30000) '
                            f'WHERE typeof("{col}") = "text" AND length("{col}") BETWEEN 2 AND 60 LIMIT 1500'
                        ).fetchall()
                        for (v,) in vals:
                            self.literals.append((f"{tbl}.{col}", v))
                    except Exception:
                        pass

                self.cards.append(
                    ColumnCard(
                        table=tbl,
                        column=col,
                        col_type=ctype or "TEXT",
                        is_pk=is_pk,
                        fk_targets=fk_map.get(col, []),
                        human_name=hname,
                        meaning=meaning,
                        samples=samples,
                    )
                )
        conn.close()

        corpus_toks = [_tokenize(c.search_text()) or ["empty"] for c in self.cards]
        self.bm25 = BM25Okapi(corpus_toks)

        texts = [f"passage: {c.search_text()}" for c in self.cards]
        embs = self.embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        embs = np.asarray(embs, dtype="float32")
        self.faiss_idx = faiss.IndexFlatIP(embs.shape[1])
        self.faiss_idx.add(embs)
        self.literal_strings = [v for _, v in self.literals]
        self.trigram_idx = {}
        for i, val in enumerate(self.literal_strings):
            vl = val.lower()
            for j in range(max(1, len(vl) - 2)):
                self.trigram_idx.setdefault(vl[j:j+3], []).append(i)

    def match_literals(self, question: str, evidence: str = "", top_n: int = 8) -> List[Tuple[str, str]]:
        if not self.literals:
            return []
        query = f"{question} {evidence}".strip()
        words = re.findall(r"[A-Za-z0-9'\-]+", query)
        phrases = set()
        for n in (1, 2, 3):
            for i in range(len(words) - n + 1):
                p = " ".join(words[i : i + n]).strip("'")
                p_low = p.lower()
                if len(p) >= 4 and not p.isdigit() and p_low not in STOPWORDS:
                    phrases.add(p)

        scored: Dict[Tuple[str, str], float] = {}
        q_low = query.lower()
        for col_ref, val in self.literals:
            v_low = val.lower()
            if len(v_low) >= 3 and not v_low.isdigit() and v_low not in STOPWORDS:
                if re.search(rf"\b{re.escape(v_low)}\b", q_low):
                    scored[(col_ref, val)] = 100.0

        for p in sorted(phrases, key=len, reverse=True)[:12]:
            pl = p.lower()
            counts = {}
            for j in range(max(1, len(pl) - 2)):
                for idx in self.trigram_idx.get(pl[j:j+3], ()):
                    counts[idx] = counts.get(idx, 0) + 1
            if not counts:
                continue
            cand_ids = sorted(counts, key=counts.get, reverse=True)[:150]
            cand_strs = [self.literal_strings[idx] for idx in cand_ids]
            hits = process.extract(
                p, cand_strs, scorer=fuzz.WRatio,
                processor=utils.default_process, limit=3, score_cutoff=88,
            )
            for _, score, pos in hits:
                key = self.literals[cand_ids[pos]]
                if len(key[1]) < 8 or key[1].lower() in STOPWORDS:
                    continue
                if score > scored.get(key, 0.0):
                    scored[key] = score

        ranked = sorted(scored.items(), key=lambda x: x[1], reverse=True)
        return [k for k, _ in ranked[:top_n]]

    def retrieve(self, question: str, evidence: str = "", top_k: int = 44) -> Tuple[str, List[str], List[Tuple[str, str]]]:
        query = f"{question} {evidence}".strip()
        matched_vals = self.match_literals(question, evidence)

        if len(self.cards) <= 30:
            selected = list(self.cards)
        else:
            q_toks = _tokenize(query)
            bm_scores = self.bm25.get_scores(q_toks)
            bm_order = np.argsort(-bm_scores)

            q_emb = self.embedder.encode([f"query: {query}"], normalize_embeddings=True, show_progress_bar=False)
            _, faiss_order = self.faiss_idx.search(np.asarray(q_emb, dtype="float32"), len(self.cards))

            rrf: Dict[int, float] = {}
            for rank, idx in enumerate(bm_order):
                rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (60.0 + rank)
            for rank, idx in enumerate(faiss_order[0]):
                if idx >= 0:
                    rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (60.0 + rank)

            top_indices = sorted(rrf.keys(), key=lambda idx: rrf[idx], reverse=True)[:top_k]
            chosen_names: Set[str] = {self.cards[i].full_name for i in top_indices}
            for col_ref, _ in matched_vals:
                chosen_names.add(col_ref)

            touched_tables = {c.table for c in self.cards if c.full_name in chosen_names}
            bridge_tables = set()
            for t in touched_tables:
                for nbr in self.fk_edges.get(t, ()):
                    if nbr not in touched_tables and len(self.fk_edges.get(nbr, ()) & touched_tables) >= 2:
                        bridge_tables.add(nbr)
            touched_tables |= bridge_tables

            selected = [
                c for c in self.cards
                if (c.full_name in chosen_names)
                or (c.table in touched_tables and c.full_name in self.pk_fk_cols)
            ]

        by_table: Dict[str, List[ColumnCard]] = {}
        for c in selected:
            by_table.setdefault(c.table, []).append(c)

        blocks = []
        for tbl, cols in by_table.items():
            qtbl = f"`{tbl}`" if tbl.lower() in ("order", "group", "by") else tbl
            col_lines = [c.ddl_line(is_last=(i == len(cols) - 1)) for i, c in enumerate(cols)]
            blocks.append(f"CREATE TABLE {qtbl} (\n" + "\n".join(col_lines) + "\n);")
        schema_str = "\n\n".join(blocks)
        return schema_str, [c.full_name for c in selected], matched_vals
