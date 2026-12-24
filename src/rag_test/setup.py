import os
import time
import psycopg
import numpy as np

from openai import OpenAI, APIConnectionError, APIStatusError, RateLimitError
from pgvector.psycopg import register_vector

DB_URL = "postgresql://postgres:postgres@localhost:5432/rag_db"

# 1. Initialize client
client = OpenAI(
  base_url="https://openrouter.ai/api/v1",
  api_key=os.environ.get("OPENROUTER_API_KEY") or "dummy",
  max_retries=0
)
EMBED_MODEL = "baai/bge-m3"
DIM = 1024 # Vector dimension for baai/bge-m3

# 2. Get embeddings method
def get_embeddings(
  texts: list[str], max_retries: int = 3, base_delay: float = 1.0
) -> np.ndarray:
  """Fetch normalized embeddings from OpenRouter API in a single batch"""
  if not texts:
    return np.empty((0, DIM), dtype=np.float32)

  for attempt in range(max_retries):
    try:
      resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
      vecs = np.array([item.embedding for item in resp.data], dtype=np.float32)
      vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
      return vecs
    
    except (RateLimitError, APIConnectionError) as e:
      if attempt == max_retries - 1:
        raise
      time.sleep(base_delay * (2**attempt))

    except APIStatusError as e:
      if e.status_code in {500, 502, 503, 504} and attempt < max_retries - 1:
        time.sleep(base_delay * (2**attempt))
      else:
        raise


if __name__ == "__main__":
  # 3. Define text corpus
  corpus = [
    ("tech", "PostgreSQL with pgvector extension allows you to search for similar vectors via SQL."),
    ("tech", "HNSW Index builds a multi-layer graph for a quick approximate search for neighbors."),
    ("sport", "Football match ended with a penalty shootout of 4:3."),
    ("sport", "For preparation for the marathon, regular long runs are important."),
    ("food", "Classic paste carbonara is prepared with guangachle, yolks and pecorino cheese."),
    ("food", "Sourdough for homemade bread requires maintaining a stable temperature."),
  ] * 500 # to get 3000 lines to see how indexes work

  unique_text = list({text for _, text in corpus})
  embeddings_map = dict(zip(unique_text, get_embeddings(unique_text)))

  # 4. Upload to postgres
  with psycopg.connect(DB_URL) as conn:
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)

    conn.execute("DROP TABLE IF EXISTS docs")
    conn.execute(f"""
      CREATE TABLE docs (
        id serial PRIMARY KEY,
        tag text,
        content text,
        embedding vector({DIM})
      )
    """)

    with conn.cursor() as cur:
      with cur.copy("COPY docs (tag, content, embedding) FROM STDIN") as copy:
        for tag, text in corpus:
          copy.write_row((tag, text, embeddings_map[text]))

    # 5. Create HNSW-Index
    conn.execute("CREATE INDEX ON docs USING hnsw (embedding vector_cosine_ops)")
    conn.execute("ANALYZE docs")

    # 6. Vectorize query and compare response
    query_vec = get_embeddings(["vector search in the db"])[0]

    print("--- Without prefilter ---")
    for tag, content, dist in conn.execute(
      "SELECT tag, content, embedding <=> %s AS dist FROM docs ORDER BY dist LIMIT 3",
      (query_vec,)
    ).fetchall():
      print(f"[{tag}] dist={dist:.4f} | {content}")

    print("\n--- With prefilter (WHERE tag = 'sport') ---")
    for tag, content, dist in conn.execute(
      "SELECT tag, content, embedding <=> %s AS dist FROM docs WHERE tag = 'sport' ORDER BY dist LIMIT 3",
      (query_vec,)
    ).fetchall():
      print(f"[{tag}] dist={dist:.4f} | {content}")