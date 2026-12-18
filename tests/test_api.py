import os, sqlite3
from fastapi.testclient import TestClient
import src.api.main as api_main

def test_api_query_and_ast_guard(tmp_path, monkeypatch):
    db_dir = tmp_path / "mini_shop"
    db_dir.mkdir()
    c = sqlite3.connect(db_dir / "mini_shop.sqlite")
    c.execute("CREATE TABLE orders (id INT PRIMARY KEY, city TEXT, amount REAL)")
    c.executemany("INSERT INTO orders VALUES (?, ?, ?)", [(1, "Mumbai", 120.5), (2, "Delhi", 80.0)])
    c.commit(); c.close()

    monkeypatch.setattr(api_main, "DB_ROOT", str(tmp_path))
    monkeypatch.setattr(api_main, "BACKEND", "stub")
    api_main._CACHE["indexes"].clear()
    client = TestClient(api_main.app)

    assert "mini_shop" in client.get("/health").json()["databases"]
    monkeypatch.setenv("VERISQL_STUB_SQL", "SELECT city, amount FROM orders WHERE city = 'Mumbai'")
    r = client.post("/query", json={"db_id": "mini_shop", "question": "orders in Mumbai"})
    assert r.status_code == 200 and r.json()["status"] == "OK" and r.json()["rows"] == [["Mumbai", 120.5]]

    monkeypatch.setenv("VERISQL_STUB_SQL", "DROP TABLE orders")
    r_bad = client.post("/query", json={"db_id": "mini_shop", "question": "drop"})
    assert r_bad.json()["status"] == "AST_REJECTED"
