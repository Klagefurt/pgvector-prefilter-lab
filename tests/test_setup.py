import pytest
from types import SimpleNamespace
import numpy as np
from unittest.mock import patch
from rag_test.setup import get_embeddings, EMBED_MODEL


@patch("rag_test.setup.client.embeddings.create")
def test_get_embeddings_standard(mock_create):
  # Fake API answer
  fake_embeddings = [
    [0.3, 0.0, 0.4, 0.0], # length = 0.5
    [1.0, 0.0, 0.0, 0.0], # length = 1.0
    [0.4, 0.3, 0.0, 0.0], # length = 0.5
  ]
  
  mock_create.return_value = SimpleNamespace(
    data=[SimpleNamespace(embedding=emb) for emb in fake_embeddings]
  )

  texts = ["text 1", "text 2"]
  result = get_embeddings(texts)

  assert isinstance(result, np.ndarray)
  assert result.dtype == np.float32
  assert result.shape == (3, 4)

  norms = np.linalg.norm(result, axis=1)
  assert np.allclose(norms, 1.0, atol=1e-6)

  mock_create.assert_called_once_with(model=EMBED_MODEL, input=texts)


@patch("rag_test.setup.client.embeddings.create")
def test_get_embeddings_empty_list(mock_create):
  texts = []
  result = get_embeddings(texts)

  assert isinstance(result, np.ndarray)
  assert result.size == 0
  assert result.dtype == np.float32
  assert result.shape == (0,)
