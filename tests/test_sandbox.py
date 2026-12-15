import sqlite3
from src.eval.sandbox import validate_read_only_sql, execute_readonly
from src.eval.metrics import execution_match

def test_blocks_writes_and_multi_statements():
    assert not validate_read_only_sql("DROP TABLE customers")[0]
    assert not validate_read_only_sql("SELECT 1; DELETE FROM customers")[0]
    assert validate_read_only_sql("WITH x AS (SELECT 1 AS a) SELECT * FROM x")[0]

def test_readonly_execution_and_match(tmp_path):
    db = tmp_path / "t.sqlite"
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE items (id INT, price REAL)")
    c.executemany("INSERT INTO items VALUES (?, ?)", [(1, 2.50001), (2, 3.0)])
    c.commit()
    c.close()

    r1 = execute_readonly(str(db), "SELECT id, price FROM items")
    r2 = execute_readonly(str(db), "SELECT id, price FROM items ORDER BY id DESC")
    assert r1.status == "OK" and r2.status == "OK"
    assert execution_match(r1.rows, r2.rows, "SELECT id, price FROM items")
    assert not execution_match(r1.rows, r2.rows, "SELECT id, price FROM items ORDER BY id ASC")
