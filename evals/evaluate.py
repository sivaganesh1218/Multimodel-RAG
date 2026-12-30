
import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen

from evals.metrics import (
    keyword_coverage,
    hit_at_k,
    recall_at_k,
    reciprocal_rank,
    extract_citations,
    citation_precision,
    citation_recall,
    is_rejected,
    latency_statistics,
    calculate_throughput,
    average_score,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_URL = "http://127.0.0.1:8000"

EVAL_DIR = Path(__file__).resolve().parent

DATASET_PATH = EVAL_DIR / "dataset.json"

RESULTS_DIR = EVAL_DIR / "results"

REQUEST_TIMEOUT = 180


# --------------------------------------------------
# Load evaluation dataset
# --------------------------------------------------

def load_dataset() -> dict:

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


# --------------------------------------------------
# Send question to FastAPI
# --------------------------------------------------

def ask_api(
    question: str,
    doc_id: str,
    top_k: int
) -> dict:

    payload = {
        "question": question,
        "doc_id": doc_id,
        "top_k": top_k
    }

    request = Request(
        url=f"{BASE_URL}/ask",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    with urlopen(request, timeout=REQUEST_TIMEOUT) as response:
        return json.loads(
            response.read().decode("utf-8")
        )


# --------------------------------------------------
# Evaluate a single test case
# --------------------------------------------------

def evaluate_case(
    case: dict,
    doc_id: str,
    top_k: int
) -> dict:

    start = time.perf_counter()

    try:
        response = ask_api(
            question=case["question"],
            doc_id=doc_id,
            top_k=top_k
        )

    except Exception as exc:

        return {
            "id": case["id"],
            "category": case["category"],
            "question": case["question"],
            "answerable": case["answerable"],
            "status": "error",
            "error": str(exc),
            "client_latency_ms": round(
                (time.perf_counter() - start) * 1000, 2
            )
        }

    client_latency_ms = round(
        (time.perf_counter() - start) * 1000, 2
    )

    answer = response.get("answer", "")
    sources = response.get("sources", [])
    timings = response.get("timings_ms", {})

    retrieved_pages = [
        source["page"]
        for source in sources
        if "page" in source
    ]

    expected_pages = case["expected_pages"]
    answerable = case["answerable"]

    rejected = is_rejected(answer)

    rejection_correct = rejected == (not answerable)

    scores = {
        "rejection_correct": rejection_correct
    }

    if answerable:

        scores.update({
            "keyword_coverage": keyword_coverage(
                answer,
                case["expected_keywords"]
            ),
            "hit_at_k": hit_at_k(
                retrieved_pages,
                expected_pages
            ),
            "recall_at_k": recall_at_k(
                retrieved_pages,
                expected_pages
            ),
            "reciprocal_rank": reciprocal_rank(
                retrieved_pages,
                expected_pages
            ),
            "citation_precision": citation_precision(
                answer,
                expected_pages
            ),
            "citation_recall": citation_recall(
                answer,
                expected_pages
            )
        })

    return {
        "id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "expected_answer": case["expected_answer"],
        "actual_answer": answer,
        "answerable": answerable,
        "expected_pages": expected_pages,
        "retrieved_pages": retrieved_pages,
        "cited_pages": extract_citations(answer),
        "rejected": rejected,
        "scores": scores,
        "timings_ms": timings,
        "client_latency_ms": client_latency_ms,
        "sources": sources,
        "status": "success"
    }


# --------------------------------------------------
# Aggregate evaluation results
# --------------------------------------------------

def aggregate_results(
    results: list[dict],
    elapsed_seconds: float
) -> dict:

    successful = [
        result for result in results
        if result["status"] == "success"
    ]

    answerable = [
        result for result in successful
        if result["answerable"]
    ]

    unanswerable = [
        result for result in successful
        if not result["answerable"]
    ]

    def metric_average(name: str):

        if not answerable:
            return None

        return average_score([
            result["scores"][name]
            for result in answerable
        ])

    def rejection_rate(cases: list[dict]):

        if not cases:
            return None

        return average_score([
            float(result["rejected"])
            for result in cases
        ])

    client_latencies = [
        result["client_latency_ms"]
        for result in successful
    ]

    server_latencies = [
        result["timings_ms"]["total_ms"]
        for result in successful
        if result["timings_ms"].get("total_ms") is not None
    ]

    rejection_accuracy = (
        average_score([
            float(result["scores"]["rejection_correct"])
            for result in successful
        ])
        if successful else None
    )

    return {
        "total_cases": len(results),
        "successful_requests": len(successful),
        "failed_requests": len(results) - len(successful),

        "request_success_rate": (
            round(len(successful) / len(results), 4)
            if results else None
        ),

        "answerable_cases_evaluated": len(answerable),
        "unanswerable_cases_evaluated": len(unanswerable),

        "quality_metrics": {
            "average_keyword_coverage": metric_average(
                "keyword_coverage"
            ),
            "hit_rate_at_k": metric_average(
                "hit_at_k"
            ),
            "page_recall_at_k": metric_average(
                "recall_at_k"
            ),
            "mrr": metric_average(
                "reciprocal_rank"
            ),
            "citation_precision": metric_average(
                "citation_precision"
            ),
            "citation_recall": metric_average(
                "citation_recall"
            ),
            "rejection_accuracy": rejection_accuracy,
            "unanswerable_rejection_rate": rejection_rate(
                unanswerable
            ),
            "false_rejection_rate": rejection_rate(
                answerable
            )
        },

        "performance_metrics": {
            "client_latency": (
                latency_statistics(client_latencies)
                if client_latencies else None
            ),
            "server_latency": (
                latency_statistics(server_latencies)
                if server_latencies else None
            ),
            "total_evaluation_seconds": round(
                elapsed_seconds, 2
            ),
            "throughput_rps": calculate_throughput(
                len(successful),
                elapsed_seconds
            )
        }
    }


# --------------------------------------------------
# Save evaluation report
# --------------------------------------------------

def save_report(report: dict) -> Path:

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_path = (
        RESULTS_DIR / f"evaluation_{timestamp}.json"
    )

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False
        )

    return output_path


# --------------------------------------------------
# Main evaluation pipeline
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only the first N test cases"
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    dataset = load_dataset()

    doc_id = dataset["doc_id"]
    top_k = dataset.get("top_k", 5)

    test_cases = dataset["test_cases"]

    if args.limit is not None:
        test_cases = test_cases[:args.limit]

    results = []

    print("=" * 60)
    print("MULTIMODAL RAG EVALUATION")
    print("=" * 60)

    print(f"Document: {dataset['document']}")
    print(f"Document ID: {doc_id}")
    print(f"Top K: {top_k}")
    print(f"Total test cases: {len(test_cases)}")

    start = time.perf_counter()

    for index, case in enumerate(test_cases, start=1):

        print(
            f"\n[{index}/{len(test_cases)}] "
            f"{case['id']} - {case['category']}",
            flush=True
        )

        print(f"Question: {case['question']}", flush=True)

        result = evaluate_case(
            case=case,
            doc_id=doc_id,
            top_k=top_k
        )

        results.append(result)

        if result["status"] == "success":

            print(f"Answer: {result['actual_answer']}")

            print(f"Scores: {result['scores']}")

            print(
                f"Latency: "
                f"{result['client_latency_ms']} ms"
            )

        else:
            print(f"ERROR: {result['error']}")

    elapsed_seconds = time.perf_counter() - start

    summary = aggregate_results(
        results,
        elapsed_seconds
    )

    report = {
        "dataset_name": dataset["dataset_name"],
        "dataset_version": dataset["version"],
        "document": dataset["document"],
        "doc_id": doc_id,
        "top_k": top_k,
        "timestamp": datetime.now().isoformat(),
        "summary": summary,
        "test_results": results
    }

    output_path = save_report(report)

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    print(json.dumps(summary, indent=2))

    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()
