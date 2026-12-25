import psycopg
from rag_test.setup import DB_URL


def benchmark(conn, label, sql, params):
  row = conn.execute(f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}", params).fetchone()
  plan_list = row[0]
  plan = plan_list[0]
  node = plan["Plan"]
  while "Plans" in node:
    node = node["Plans"][0]
  scan_type = node["Node Type"]
  
  print(f"=== {label} ===")
  print(f"Scan type:      {scan_type}")
  print(f"Planning Time:  {plan['Planning Time']:.3f} ms")
  print(f"Execution Time: {plan['Execution Time']:.3f} ms\n")


with psycopg.connect(DB_URL) as conn:
  query_vec = conn.execute("SELECT embedding FROM docs WHERE id=1").fetchone()[0]

  benchmark(
    conn,
    "Without prefilter",
    "SELECT tag, content, embedding <=> %s AS dist FROM docs ORDER BY dist LIMIT 3;",
    (query_vec,),
  )

  benchmark(
    conn,
    "With prefilter (WHERE tag='sport')",
    "SELECT tag, content, embedding <=> %s AS dist FROM docs WHERE tag = 'sport' ORDER BY dist LIMIT 3;",
    (query_vec,),
  )

