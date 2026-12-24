import psycopg
from rag_test.setup import DB_URL


with psycopg.connect(DB_URL) as conn:
  query_vec = conn.execute("SELECT embedding FROM docs WHERE id=1").fetchone()[0]

  print("--- Without prefilter ---")
  plan_no_filter = conn.execute(
    """
    EXPLAIN ANALYZE
    SELECT tag, content, embedding <=> %s AS dist
    FROM docs
    ORDER BY dist
    LIMIT 3;
    """,
    (query_vec,)
  ).fetchall()
  for row in plan_no_filter:
    print(row[0])

  print("--- With prefilter (WHERE tag='sport') ---")
  plan_with_filter = conn.execute(
    """
    EXPLAIN ANALYZE
    SELECT tag, content, embedding <=> %s AS dist
    FROM docs
    WHERE tag = 'sport'
    ORDER BY dist
    LIMIT 3;
    """,
    (query_vec,)
  ).fetchall()
  for row in plan_with_filter:
    print(row[0])