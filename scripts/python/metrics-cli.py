#!/usr/bin/env python3

import argparse
import csv
import json
import math
import os
import pickle
import statistics
import warnings
from pathlib import Path
from urllib.parse import urlparse

DEFAULT_HOST = "http://localhost:9200"
DEFAULT_INDEX = "test-index-new"
DEFAULT_QUERY_FILE = Path(__file__).with_name("ncbi_queries_10.tsv")
DEFAULT_VECTORIZER_FILE = Path(__file__).with_name("tfidf_vect.pkl")
HYBRID_PIPELINE = "hybrid-search-pipeline"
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
SEARCH_METHODS = ("bm25", "knn", "hybrid")
DEFAULT_K_VALUES = (1, 3, 5, 10)

warnings.filterwarnings("ignore")

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Run query evaluation against OpenSearch and report ranking metrics."
        )
    )
    parser.add_argument(
        "--queries-file",
        "--queries",
        dest="queries_file",
        type=Path,
        default=DEFAULT_QUERY_FILE,
        help="TSV with 'query' and JSON-list 'answers' columns.",
    )
    parser.add_argument(
        "--query-method",
        "--mode",
        choices=(*SEARCH_METHODS, "all"),
        default="all",
        help="Search method to evaluate (default: all; hybrid is opt-in).",
    )
    parser.add_argument(
        "--hybrid",
        type=str.lower,
        choices=("true", "false"),
        default="false",
        metavar="{True,False}",
        help="Include hybrid search when --query-method is all or hybrid.",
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
        type=int,
        default=10,
        help="Number of search results to retrieve per query (default: 10).",
    )
    parser.add_argument(
        "--k-values",
        nargs="+",
        type=int,
        default=list(DEFAULT_K_VALUES),
        help="Ranking cutoffs for the reported metrics (default: 1 3 5 10).",
    )
    parser.add_argument(
        "--vectorizer-file",
        type=Path,
        default=DEFAULT_VECTORIZER_FILE,
        help="Pickled vectorizer used to create the index vectors.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60,
        help="OpenSearch request timeout in seconds (default: 60).",
    )

    args = parser.parse_args(argv)
    args.hybrid = args.hybrid == "true"
    if args.query_method == "hybrid" and not args.hybrid:
        parser.error("--query-method hybrid requires --hybrid True.")
    if args.top_k < 1:
        parser.error("--top-k must be at least 1.")
    if not args.k_values or any(k < 1 for k in args.k_values):
        parser.error("--k-values must contain positive integers.")
    if len(set(args.k_values)) != len(args.k_values):
        parser.error("--k-values must not contain duplicates.")
    if args.top_k < max(args.k_values):
        parser.error("--top-k must be at least the largest --k-values cutoff.")
    if args.timeout <= 0:
        parser.error("--timeout must be positive.")
    return args


def load_queries(path):
    queries = []
    try:
        with path.open(encoding="utf-8-sig", newline="") as query_file:
            reader = csv.DictReader(query_file, delimiter="\t")
            if not reader.fieldnames or not {"query", "answers"}.issubset(
                reader.fieldnames
            ):
                raise ValueError(
                    "The query TSV must have 'query' and 'answers' columns."
                )

            for row_number, row in enumerate(reader, start=2):
                query = (row.get("query") or "").strip()
                if not query:
                    raise ValueError(f"Missing query text on TSV row {row_number}.")

                try:
                    answers = json.loads(row.get("answers") or "")
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON answers on TSV row {row_number}: {error}"
                    ) from error

                if not isinstance(answers, list) or not answers:
                    raise ValueError(
                        f"Answers on TSV row {row_number} must be a non-empty JSON list."
                    )
                if any(
                    isinstance(answer, bool)
                    or not isinstance(answer, (str, int))
                    or not str(answer).strip()
                    for answer in answers
                ):
                    raise ValueError(
                        f"Answers on TSV row {row_number} must contain UID strings."
                    )

                queries.append((query, [str(answer).strip() for answer in answers]))
    except OSError as error:
        raise ValueError(f"Could not read query file '{path}': {error}") from error

    if not queries:
        raise ValueError(f"Query file '{path}' contains no queries.")
    return queries


def recall_precision_f1(actual, predicted, k):
    if not actual:
        raise ValueError("Each query must have at least one relevant UID.")
    if k < 1:
        raise ValueError("Metric cutoff k must be at least 1.")

    relevant = set(actual)
    found = relevant.intersection(predicted[:k])
    recall = len(found) / len(relevant)
    precision = len(found) / k
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0
    )
    return precision, recall, f1


def MRR(actual, predicted, k):
    relevant = set(actual)
    for rank, uid in enumerate(predicted[:k], start=1):
        if uid in relevant:
            return 1 / rank
    return 0


def nDCG(true_labels, pred_labels, k, form="linear"):
    if not true_labels:
        raise ValueError("Each query must have at least one relevant UID.")
    if k < 1:
        raise ValueError("Metric cutoff k must be at least 1.")
    if form not in {"linear", "exponential", "exp"}:
        raise ValueError("form must be 'linear' or 'exponential'.")

    relevant = set(true_labels)
    predicted_gains = [
        1.0 if label in relevant else 0.0 for label in pred_labels[:k]
    ]
    dcg = sum(
        gain / math.log2(rank + 1)
        for rank, gain in enumerate(predicted_gains, start=1)
    )
    ideal_count = min(len(set(true_labels)), k)
    idcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )
    if form in {"exponential", "exp"}:
        dcg = sum(
            (2**gain - 1) / math.log2(rank + 1)
            for rank, gain in enumerate(predicted_gains, start=1)
        )
        idcg = sum(
            (2**1 - 1) / math.log2(rank + 1)
            for rank in range(1, ideal_count + 1)
        )
    return dcg / idcg


def create_list_metrics(actual, predicted, list_k=DEFAULT_K_VALUES):
    if len(actual) != len(predicted):
        raise ValueError("Actual and predicted results must have equal lengths.")
    if not actual:
        raise ValueError("At least one query is required to calculate metrics.")

    means = [[], [], [], [], []]
    for k in list_k:
        scores = [[], [], [], [], []]
        for relevant_uids, predicted_uids in zip(actual, predicted):
            precision, recall, f1 = recall_precision_f1(
                relevant_uids, predicted_uids, k
            )
            scores[0].append(precision)
            scores[1].append(recall)
            scores[2].append(f1)
            scores[3].append(nDCG(relevant_uids, predicted_uids, k))
            scores[4].append(MRR(relevant_uids, predicted_uids, k))
        for metric_means, query_scores in zip(means, scores):
            metric_means.append(statistics.fmean(query_scores))
    return means


def create_results(list_precision, list_recall, list_f1, list_ndcg, list_mrr, list_k):
    rows = [
        (
            k,
            list_precision[index],
            list_recall[index],
            list_f1[index],
            list_ndcg[index],
            list_mrr[index],
        )
        for index, k in enumerate(list_k)
    ]
    headers = ("k", "Precision", "Recall", "F1", "nDCG", "MRR")
    lines = ["  ".join(f"{header:>10}" for header in headers)]
    lines.extend(
        "  ".join(
            f"{value:>10.2f}" if index else f"{value:>10}"
            for index, value in enumerate(row)
        )
        for row in rows
    )
    return "\n".join(lines)


def build_search_body(method, query, query_vector, top_k):
    body = {
        "size": top_k,
        "_source": {"exclude": ["my_vector_1"]},
    }
    if method == "bm25":
        body["query"] = {"match": {"my_abstract": query}}
    elif method == "knn":
        body["query"] = {
            "knn": {
                "my_vector_1": {
                    "vector": query_vector,
                    "k": top_k,
                }
            }
        }
    elif method == "hybrid":
        body["query"] = {
            "hybrid": {
                "queries": [
                    {"match": {"my_abstract": {"query": query}}},
                    {
                        "knn": {
                            "my_vector_1": {
                                "vector": query_vector,
                                "k": top_k,
                            }
                        }
                    },
                ]
            }
        }
    else:
        raise ValueError(f"Unsupported query method: {method}")
    return body


def search(session, host, index_name, method, query, query_vector, top_k, timeout):
    pipeline = HYBRID_PIPELINE if method == "hybrid" else None
    params = {"search_pipeline": pipeline} if pipeline else None
    response = session.post(
        f"{host.rstrip('/')}/{index_name}/_search",
        params=params,
        headers=request_headers(host),
        json=build_search_body(method, query, query_vector, top_k),
        timeout=timeout,
    )
    response.raise_for_status()
    hits = response.json()["hits"]["hits"]
    return [str(hit["_id"]) for hit in hits]


def main(argv=None):
    args = parse_args(argv)
    try:
        queries = load_queries(args.queries_file)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    import requests

    if args.query_method == "all":
        methods = SEARCH_METHODS if args.hybrid else ("bm25", "knn")
    else:
        methods = (args.query_method,)
    vectorizer = None
    if any(method in {"knn", "hybrid"} for method in methods):
        with args.vectorizer_file.open("rb") as vectorizer_file:
            vectorizer = pickle.load(vectorizer_file)

    actual = [answers for _, answers in queries]
    predictions = {method: [] for method in methods}
    with requests.Session() as session:
        for query, _ in queries:
            query_vector = None
            if vectorizer is not None:
                query_vector = (
                    vectorizer.transform([query]).toarray().tolist()[0]
                )
            for method in methods:
                predictions[method].append(
                    search(
                        session,
                        args.host,
                        args.index_name,
                        method,
                        query,
                        query_vector,
                        args.top_k,
                        args.timeout,
                    )
                )

    for method in methods:
        results = create_results(
            *create_list_metrics(actual, predictions[method], args.k_values),
            args.k_values,
        )
        print(
            f"\n{method.upper()} | index={args.index_name} "
            f"| queries={len(queries)}"
        )
        print(results)


if __name__ == "__main__":
    main()
