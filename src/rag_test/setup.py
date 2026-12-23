import os
import time
import numpy as np

from openai import OpenAI, APIConnectionError, APIStatusError, RateLimitError

# 1. Initialize client
client = OpenAI(
  base_url="https://openrouter.ai",
  api_key=os.environ.get("OPENROUTER_API_KEY"),
  max_retries=0
)
EMBED_MODEL = "baai/bge-m3"
DIM = 1024 # Vector dimension for baai/bge-m3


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