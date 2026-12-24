from unittest.mock import MagicMock, patch

import pytest
# import requests

from rag_companion.agent import root_agent
from rag_companion.tools import (
    embed_query,
    get_vectorizer,
    search_opensearch_bm25,
    search_opensearch_hybrid,
    search_opensearch_knn,
)


# def _is_opensearch_reachable() -> bool:
#     try:
#         res = requests.get("http://localhost:9200", timeout=2)
#         return res.status_code == 200
#     except Exception:
#         return False


@pytest.mark.unit
def test_agent_structure_and_tools():
    """Verify that root_agent has the 3 OpenSearch tools and expected configuration."""
    assert root_agent.name == "rag_companion"
    assert len(root_agent.tools) == 3

    tool_names = [tool.name for tool in root_agent.tools]
    assert "search_opensearch_bm25" in tool_names
    assert "search_opensearch_knn" in tool_names
    assert "search_opensearch_hybrid" in tool_names

    # Check instruction guidelines
    instruction = root_agent.instruction
    assert "search_opensearch_bm25" in instruction
    assert "search_opensearch_knn" in instruction
    assert "search_opensearch_hybrid" in instruction
    assert "5 to 10" in instruction or "5-10" in instruction
    assert "summary" in instruction.lower()


@pytest.mark.unit
def test_vectorizer_and_embedding():
    """Verify loading vectorizer and embedding a text query."""
    vectorizer = get_vectorizer()
    assert vectorizer is not None

    query = "colorectal cancer risk"
    embedding = embed_query(query)
    assert isinstance(embedding, list)
    assert len(embedding) == 128
    assert all(isinstance(val, float) for val in embedding)
    assert any(val > 0.0 for val in embedding)


@patch("rag_companion.tools.requests.post")
@pytest.mark.unit
def test_search_bm25_query_construction(mock_post):
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "hits": {
            "hits": [
                {
                    "_id": "12345",
                    "_score": 4.5,
                    "_source": {"my_abstract": "Sample abstract text"},
                }
            ]
        }
    }
    mock_post.return_value = mock_response

    results = search_opensearch_bm25("BRCA1 mutation", limit=5)

    assert len(results) == 1
    assert results[0]["id"] == "12345"
    assert results[0]["score"] == 4.5
    assert results[0]["abstract"] == "Sample abstract text"

    # Verify query payload
    call_args = mock_post.call_args
    body = call_args[1]["json"]
    assert body["size"] == 5
    assert body["_source"] == {"exclude": ["my_vector_1"]}
    assert body["query"] == {"match": {"my_abstract": "BRCA1 mutation"}}


@patch("rag_companion.tools.requests.post")
@pytest.mark.unit
def test_search_knn_query_construction(mock_post):
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "hits": {
            "hits": [
                {
                    "_id": "67890",
                    "_score": 0.85,
                    "_source": {"my_abstract": "k-NN matched abstract"},
                }
            ]
        }
    }
    mock_post.return_value = mock_response

    results = search_opensearch_knn("retinoblastoma RB1", limit=7)

    assert len(results) == 1
    assert results[0]["id"] == "67890"
    assert results[0]["score"] == 0.85

    call_args = mock_post.call_args
    body = call_args[1]["json"]
    assert body["size"] == 7
    knn_clause = body["query"]["knn"]["my_vector_1"]
    assert knn_clause["k"] == 7
    assert len(knn_clause["vector"]) == 128


@patch("rag_companion.tools.requests.put")
@patch("rag_companion.tools.requests.get")
@patch("rag_companion.tools.requests.post")
@pytest.mark.unit
def test_search_hybrid_query_construction(mock_post, mock_get, mock_put):
    mock_get.return_value.status_code = 200
    mock_post_resp = MagicMock()
    mock_post_resp.status_code = 200
    mock_post_resp.json.return_value = {
        "hits": {
            "hits": [
                {
                    "_id": "11111",
                    "_score": 1.0,
                    "_source": {"my_abstract": "Hybrid matched abstract"},
                }
            ]
        }
    }
    mock_post.return_value = mock_post_resp

    results = search_opensearch_hybrid("ataxia telangiectasia ATM", limit=10)

    assert len(results) == 1
    assert results[0]["id"] == "11111"

    call_args = mock_post.call_args
    params = call_args[1]["params"]
    assert params == {"search_pipeline": "hybrid-search-pipeline"}

    body = call_args[1]["json"]
    assert body["size"] == 10
    hybrid_queries = body["query"]["hybrid"]["queries"]
    assert len(hybrid_queries) == 2
    assert "match" in hybrid_queries[0]
    assert "knn" in hybrid_queries[1]


@pytest.mark.unit
def test_limit_clamping():
    """Verify limit is clamped between 5 and 10."""
    with patch("rag_companion.tools.requests.post") as mock_post:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"hits": {"hits": []}}
        mock_post.return_value = mock_resp

        # Below 5 should clamp to 5
        search_opensearch_bm25("query", limit=2)
        assert mock_post.call_args[1]["json"]["size"] == 5

        # Above 10 should clamp to 10
        search_opensearch_bm25("query", limit=25)
        assert mock_post.call_args[1]["json"]["size"] == 10


# @pytest.mark.skipif(not _is_opensearch_reachable(), reason="OpenSearch not reachable")
# def test_live_opensearch_queries():
#     """Live integration test against running OpenSearch instance."""
#     query = "colorectal cancer risk"

#     # BM25
#     bm25_hits = search_opensearch_bm25(query, limit=5)
#     assert isinstance(bm25_hits, list)
#     assert len(bm25_hits) >= 1
#     assert "id" in bm25_hits[0]
#     assert "abstract" in bm25_hits[0]

#     # k-NN
#     knn_hits = search_opensearch_knn(query, limit=5)
#     assert isinstance(knn_hits, list)
#     assert len(knn_hits) >= 1
#     assert "id" in knn_hits[0]
#     assert "abstract" in knn_hits[0]

#     # Hybrid
#     hybrid_hits = search_opensearch_hybrid(query, limit=5)
#     assert isinstance(hybrid_hits, list)
#     assert len(hybrid_hits) >= 1
#     assert "id" in hybrid_hits[0]
#     assert "abstract" in hybrid_hits[0]


@pytest.mark.unit
@patch("rag_companion.tools.google_id_token.fetch_id_token", return_value="tok-123")
def test_request_headers_add_id_token_only_for_remote_hosts(mock_fetch):
    from rag_companion.tools import _request_headers

    assert "Authorization" not in _request_headers("http://localhost:9200")
    headers = _request_headers("https://opensearch-service-1098449730426.us-central1.run.app")
    assert headers["Authorization"] == "Bearer tok-123"
    assert mock_fetch.call_args[0][1] == "https://opensearch-service-1098449730426.us-central1.run.app"
