import argparse
import json
import os
import pickle
from pathlib import Path
from urllib.parse import urlparse

import requests

DEFAULT_HOST = "http://localhost:9200"
DEFAULT_INDEX = "test-index-new"
HYBRID_PIPELINE = "hybrid-search-pipeline"
DEFAULT_VECTORIZER_FILE = Path(__file__).with_name("tfidf_vect.pkl")
JSON_HEADERS = {"Content-Type": "application/json"}


LOCAL_HOSTNAMES = {"localhost", "127.0.0.1"}


def request_headers(host):
    """Return JSON headers, adding a Google ID token for IAM-protected remote hosts.

    Local hosts get no token. For remote hosts, OS_ID_TOKEN is used if set;
    otherwise a token is fetched with google-auth for the host as audience.
    """
    headers = dict(JSON_HEADERS)
    if urlparse(host).hostname in LOCAL_HOSTNAMES:
        return headers
    token = os.environ.get("OS_ID_TOKEN")
    if not token:
        from google.auth.transport.requests import Request
        from google.oauth2 import id_token

        token = id_token.fetch_id_token(Request(), host)
    headers["Authorization"] = f"Bearer {token}"
    return headers


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Query an OpenSearch index with BM25, k-NN, and opt-in hybrid search."
        )
    )
    parser.add_argument(
        "query_text",
        nargs="?",
        help="Text to search for (or pass with --query).",
    )
    parser.add_argument("--query", dest="query_option", help="Text to search for.")
    parser.add_argument(
        "--query-method",
        "--mode",
        dest="query_method",
        choices=("bm25", "knn", "hybrid", "all"),
        default="all",
        help="Search method to run (default: all; hybrid is opt-in).",
    )
    parser.add_argument(
        "--hybrid",
        type=str.lower,
        choices=("true", "false"),
        default="false",
        metavar="{True,False}",
        help="Enable hybrid search when --query-method is all or hybrid.",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("OS_HOST", DEFAULT_HOST),
        help="OpenSearch URL or local proxy endpoint.",
    )
    parser.add_argument(
        "--index-name",
        "--index",
        dest="index_name",
        default=os.environ.get("INDEX_NAME", DEFAULT_INDEX),
        help="Index to query.",
    )
    parser.add_argument(
        "--top-k",
        "--limit",
        dest="limit",
        type=int,
        default=5,
        help="Maximum results per search (default: 5).",
    )
    parser.add_argument(
        "--vectorizer-file",
        type=Path,
        default=DEFAULT_VECTORIZER_FILE,
        help="Pickled vectorizer created by index-documents.py.",
    )
    args = parser.parse_args()
    args.hybrid = args.hybrid == "true"
    if args.query_method == "hybrid" and not args.hybrid:
        parser.error("--query-method hybrid requires --hybrid True.")
    if args.query_text and args.query_option:
        parser.error(
            "Provide the query either as a positional argument or with --query."
        )
    args.query = args.query_option or args.query_text
    if not args.query or not args.query.strip():
        parser.error("A query is required.")
    if args.limit < 1:
        parser.error("--top-k must be at least 1.")
    return args


def search(session, host, index_name, body, pipeline=None):
    params = {"search_pipeline": pipeline} if pipeline else None
    response = session.post(
        f"{host.rstrip('/')}/{index_name}/_search",
        params=params,
        headers=request_headers(host),
        json=body,
    )
    response.raise_for_status()
    return response.json()["hits"]["hits"]


def display_results(method, hits):
    print(f"\n{method} results:")
    print(json.dumps(hits, indent=2))


def main():
    args = parse_args()
    host = args.host.rstrip("/")
    source = {"exclude": ["my_vector_1"]}
    vector_query = None

    if args.query_method in {"knn", "hybrid", "all"}:
        with args.vectorizer_file.open("rb") as vectorizer_file:
            vectorizer = pickle.load(vectorizer_file)
        vector_query = (
            vectorizer.transform([args.query]).toarray().tolist()[0]
        )

    with requests.Session() as session:
        if args.query_method in {"bm25", "all"}:
            bm25_query = {
                "size": args.limit,
                "_source": source,
                "query": {"match": {"my_abstract": args.query}},
            }
            display_results(
                "BM25",
                search(session, host, args.index_name, bm25_query),
            )

        if args.query_method in {"knn", "all"}:
            knn_query = {
                "size": args.limit,
                "_source": source,
                "query": {
                    "knn": {
                        "my_vector_1": {
                            "vector": vector_query,
                            "k": args.limit,
                        },
                    },
                },
            }
            display_results(
                "k-NN",
                search(session, host, args.index_name, knn_query),
            )

        if args.query_method == "hybrid" or (
            args.query_method == "all" and args.hybrid
        ):
            hybrid_query = {
                "size": args.limit,
                "_source": source,
                "query": {
                    "hybrid": {
                        "queries": [
                            {"match": {"my_abstract": {"query": args.query}}},
                            {
                                "knn": {
                                    "my_vector_1": {
                                        "vector": vector_query,
                                        "k": args.limit,
                                    },
                                },
                            },
                        ],
                    },
                },
            }
            display_results(
                "Hybrid",
                search(
                    session,
                    host,
                    args.index_name,
                    hybrid_query,
                    pipeline=HYBRID_PIPELINE,
                ),
            )


if __name__ == "__main__":
    main()
