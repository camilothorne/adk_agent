import json
import logging
import os
import pickle
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from google.auth.transport.requests import Request as GoogleAuthRequest
from google.oauth2 import id_token as google_id_token

logger = logging.getLogger(__name__)

# OpenSearch and vectorizer defaults
DEFAULT_HOST = os.environ.get("OS_HOST", "http://localhost:9200")
DEFAULT_INDEX = os.environ.get("INDEX_NAME", "test-index-new")
HYBRID_PIPELINE = os.environ.get("HYBRID_PIPELINE", "hybrid-search-pipeline")
JSON_HEADERS = {"Content-Type": "application/json"}
SOURCE_EXCLUDE = {"exclude": ["my_vector_1"]}
LOCAL_HOSTNAMES = {"localhost", "127.0.0.1"}

DEFAULT_VECTORIZER_PATH = Path(__file__).resolve().parent / "tfidf_vect.pkl"
_vectorizer: Any = None


def _request_headers(host: str) -> dict[str, str]:
    """Build request headers, adding a Google ID token for IAM-protected remote hosts.

    Cloud Run services that require IAM reject requests without a Google-signed
    ID token whose audience is the service URL. Local hosts get no token.
    """
    headers = dict(JSON_HEADERS)
    if urlparse(host).hostname in LOCAL_HOSTNAMES:
        return headers
    token = os.environ.get("OS_ID_TOKEN") or google_id_token.fetch_id_token(
        GoogleAuthRequest(), host
    )
    headers["Authorization"] = f"Bearer {token}"
    return headers


def get_vectorizer():
    """Load and cache the TF-IDF vectorizer from the pickle file."""
    global _vectorizer
    if _vectorizer is None:
        vect_env = os.environ.get("VECTORIZER_FILE")
        candidates = [
            Path(vect_env) if vect_env else None,
            DEFAULT_VECTORIZER_PATH,
            Path("tfidf_vect.pkl"),
            Path(__file__).resolve().parent / "tfidf_vect.pkl",
        ]
        chosen_path = next((p for p in candidates if p and p.is_file()), None)
        if chosen_path is None:
            raise FileNotFoundError("Could not locate tfidf_vect.pkl vectorizer file.")
        with chosen_path.open("rb") as f:
            _vectorizer = pickle.load(f)
    return _vectorizer


def embed_query(query: str) -> list[float]:
    """Embed query text using the TF-IDF vectorizer.

    Args:
        query: Query string to transform into a vector embedding.

    Returns:
        List of float values representing the embedding.
    """
    vectorizer = get_vectorizer()
    return vectorizer.transform([query]).toarray().tolist()[0]


def execute_search(
    body: dict,
    host: str | None = None,
    index_name: str | None = None,
    pipeline: str | None = None,
) -> list[dict]:
    """Execute search query against OpenSearch and return formatted hits.

    Args:
        body: OpenSearch query DSL body.
        host: OpenSearch host URL.
        index_name: Index to query.
        pipeline: Optional search pipeline name.

    Returns:
        List of dicts with id, score, and abstract.
    """
    target_host = (host or os.environ.get("OS_HOST", DEFAULT_HOST)).rstrip("/")
    target_index = index_name or os.environ.get("INDEX_NAME", DEFAULT_INDEX)
    params = {"search_pipeline": pipeline} if pipeline else None
    url = f"{target_host}/{target_index}/_search"

    response = requests.post(
        url, params=params, headers=_request_headers(target_host), json=body, timeout=30
    )
    response.raise_for_status()

    hits = response.json().get("hits", {}).get("hits", [])
    results = []
    for hit in hits:
        results.append({
            "id": hit.get("_id"),
            "score": hit.get("_score"),
            "abstract": hit.get("_source", {}).get("my_abstract", ""),
        })
    return results


def ensure_hybrid_pipeline(host: str | None = None) -> None:
    """Ensure that the OpenSearch search pipeline for hybrid search exists."""
    target_host = (host or os.environ.get("OS_HOST", DEFAULT_HOST)).rstrip("/")
    pipeline_name = os.environ.get("HYBRID_PIPELINE", HYBRID_PIPELINE)
    url = f"{target_host}/_search/pipeline/{pipeline_name}"
    try:
        check = requests.get(url, headers=_request_headers(target_host), timeout=5)
        if check.status_code == 200:
            return
    except Exception:
        pass

    pipeline_body = {
        "description": "Post processor for hybrid search",
        "phase_results_processors": [
            {
                "normalization-processor": {
                    "normalization": {"technique": "min_max"},
                    "combination": {
                        "technique": "arithmetic_mean",
                        "parameters": {"weights": [0.5, 0.5]},
                    },
                }
            }
        ],
    }
    try:
        requests.put(
            url, headers=_request_headers(target_host), json=pipeline_body, timeout=10
        )
    except Exception as e:
        logger.warning("Could not automatically create hybrid pipeline: %s", e)


def search_opensearch_bm25(query: str, limit: int = 5) -> list[dict]:
    """Query OpenSearch using lexical BM25 matching on abstract text.

    Args:
        query: The biomedical query text to search for.
        limit: Number of top results to return (between 5 and 10).

    Returns:
        List of matching document hits with id, score, and abstract.
    """
    effective_limit = max(5, min(int(limit), 10))
    bm25_query = {
        "size": effective_limit,
        "_source": SOURCE_EXCLUDE,
        "query": {"match": {"my_abstract": query}},
    }
    return execute_search(bm25_query)


def search_opensearch_knn(query: str, limit: int = 5) -> list[dict]:
    """Query OpenSearch using k-NN dense vector search after embedding the query.

    Args:
        query: The biomedical query text to search for.
        limit: Number of top results to return (between 5 and 10).

    Returns:
        List of matching document hits with id, score, and abstract.
    """
    effective_limit = max(5, min(int(limit), 10))
    vector_query = embed_query(query)
    knn_query = {
        "size": effective_limit,
        "_source": SOURCE_EXCLUDE,
        "query": {
            "knn": {
                "my_vector_1": {
                    "vector": vector_query,
                    "k": effective_limit,
                },
            },
        },
    }
    return execute_search(knn_query)


def search_opensearch_hybrid(query: str, limit: int = 5) -> list[dict]:
    """Query OpenSearch using hybrid search (BM25 + k-NN vector search) with embedded query.

    Args:
        query: The biomedical query text to search for.
        limit: Number of top results to return (between 5 and 10).

    Returns:
        List of matching document hits with id, score, and abstract.
    """
    effective_limit = max(5, min(int(limit), 10))
    ensure_hybrid_pipeline()
    vector_query = embed_query(query)
    pipeline_name = os.environ.get("HYBRID_PIPELINE", HYBRID_PIPELINE)
    hybrid_query = {
        "size": effective_limit,
        "_source": SOURCE_EXCLUDE,
        "query": {
            "hybrid": {
                "queries": [
                    {"match": {"my_abstract": {"query": query}}},
                    {
                        "knn": {
                            "my_vector_1": {
                                "vector": vector_query,
                                "k": effective_limit,
                            },
                        },
                    },
                ],
            },
        },
    }
    return execute_search(hybrid_query, pipeline=pipeline_name)
