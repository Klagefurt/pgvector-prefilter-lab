import os
import numpy as np

from openai import OpenAI

# 1. Initialize client
client = OpenAI(
  base_url="https://openrouter.ai",
  api_key=os.environ.get("OPENROUTER_API_KEY")
)
EMBED_MODEL = "baai/bge-m3"
DIM = 1024 # Vector dimension for baai/bge-m3


def get_embeddings(texts: list[str]) -> np.ndarray:
  """Fetch normalized embeddings from OpenRouter API in a single batch"""
  if not texts:
    return np.empty((0,), dtype=np.float32)

  resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
  vecs = np.array([item.embedding for item in resp.data], dtype=np.float32)
  vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
  return vecs