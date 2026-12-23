import pytest
from types import SimpleNamespace
import numpy as np
from openai import APIError, RateLimitError
from unittest.mock import patch, MagicMock
from rag_test.setup import get_embeddings, EMBED_MODEL, DIM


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
  assert result.shape == (0, DIM)


@patch("rag_test.setup.client.embeddings.create",
  side_effect=APIError(
    message="API Error", request=MagicMock(), body=None
  )
)
def test_get_embeddings_handle_api_error(mock_create):
  with pytest.raises(APIError):
    get_embeddings(["Some random text"])

  mock_create.assert_called_once()


@patch("rag_test.setup.time.sleep")
@patch("rag_test.setup.client.embeddings.create")
def test_get_embeddings_retry_success(mock_create, mock_sleep):
  rate_limit_err = RateLimitError(
    message="Rate Limit", response=MagicMock(status_code=429), body=None
  )

  success_resp = SimpleNamespace(
    data=[SimpleNamespace(embedding=[0.1, 0.4, 0.8])]
  )

  mock_create.side_effect = [rate_limit_err, rate_limit_err, success_resp]

  texts = ["Text 1"]
  result = get_embeddings(texts=texts, max_retries=3, base_delay=1.0)

  assert isinstance(result, np.ndarray)
  assert result.size == 3
  assert result.shape == (1, 3)
  assert mock_create.call_count == 3
  assert mock_sleep.call_count == 2
