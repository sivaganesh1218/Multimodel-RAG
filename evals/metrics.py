
import math
import re
from statistics import mean


# --------------------------------------------------
# Text normalization
# --------------------------------------------------

def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[-–—]", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# --------------------------------------------------
# Keyword coverage
# --------------------------------------------------

def keyword_coverage(
    answer: str,
    expected_keywords: list[str]
) -> float:

    if not expected_keywords:
        return 0.0

    normalized_answer = normalize_text(answer)

    matched = sum(
        normalize_text(keyword) in normalized_answer
        for keyword in expected_keywords
    )

    return round(matched / len(expected_keywords), 4)


# --------------------------------------------------
# Retrieval metrics
# --------------------------------------------------

def hit_at_k(
    retrieved_pages: list[int],
    expected_pages: list[int]
) -> float:

    if not expected_pages:
        return 0.0

    return float(
        bool(set(retrieved_pages) & set(expected_pages))
    )


def recall_at_k(
    retrieved_pages: list[int],
    expected_pages: list[int]
) -> float:

    if not expected_pages:
        return 0.0

    relevant = set(expected_pages)
    retrieved = set(retrieved_pages)

    matched = relevant & retrieved

    return round(len(matched) / len(relevant), 4)


def reciprocal_rank(
    retrieved_pages: list[int],
    expected_pages: list[int]
) -> float:

    relevant = set(expected_pages)

    for rank, page in enumerate(retrieved_pages, start=1):

        if page in relevant:
            return round(1 / rank, 4)

    return 0.0


# --------------------------------------------------
# Citation metrics
# --------------------------------------------------

def extract_citations(answer: str) -> list[int]:

    matches = re.findall(
        r"\bp(?:age)?\.?\s*(\d+)\b",
        answer,
        flags=re.IGNORECASE
    )

    return sorted(set(int(page) for page in matches))


def citation_precision(
    answer: str,
    expected_pages: list[int]
) -> float:

    cited = set(extract_citations(answer))
    expected = set(expected_pages)

    if not cited:
        return 0.0

    correct = cited & expected

    return round(len(correct) / len(cited), 4)


def citation_recall(
    answer: str,
    expected_pages: list[int]
) -> float:

    cited = set(extract_citations(answer))
    expected = set(expected_pages)

    if not expected:
        return 0.0

    correct = cited & expected

    return round(len(correct) / len(expected), 4)


# --------------------------------------------------
# Rejection detection
# --------------------------------------------------

def is_rejected(answer: str) -> bool:

    answer = normalize_text(answer)

    rejection_patterns = [
        "could not find",
        "cannot find",
        "couldnt find",
        "not found in",
        "not mentioned",
        "not provided",
        "not available in",
        "does not contain",
        "does not mention",
        "does not recommend",
        "does not explicitly recommend",
        "does not explicitly mention",
        "does not explicitly provide",
        "not enough information",
        "insufficient information",
        "no matching content",
        "no relevant information",
        "not specified"
    ]

    return any(
        pattern in answer
        for pattern in rejection_patterns
    )

# --------------------------------------------------
# Latency metrics
# --------------------------------------------------

def percentile(
    values: list[float],
    p: float
) -> float:

    if not 0 <= p <= 100:
        raise ValueError("Percentile must be between 0 and 100.")

    if not values:
        return 0.0

    ordered = sorted(values)

    index = (len(ordered) - 1) * (p / 100)

    lower = math.floor(index)
    upper = math.ceil(index)

    if lower == upper:
        return round(ordered[lower], 2)

    weight = index - lower

    result = (
        ordered[lower] * (1 - weight)
        + ordered[upper] * weight
    )

    return round(result, 2)


def latency_statistics(
    latencies: list[float]
) -> dict:

    if not latencies:
        return {
            "average_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0
        }

    return {
        "average_ms": round(mean(latencies), 2),
        "p50_ms": percentile(latencies, 50),
        "p95_ms": percentile(latencies, 95),
        "min_ms": round(min(latencies), 2),
        "max_ms": round(max(latencies), 2)
    }


# --------------------------------------------------
# Throughput
# --------------------------------------------------

def calculate_throughput(
    total_requests: int,
    elapsed_seconds: float
) -> float:

    if elapsed_seconds <= 0:
        return 0.0

    return round(
        total_requests / elapsed_seconds,
        4
    )


# --------------------------------------------------
# Aggregate scores
# --------------------------------------------------

def average_score(scores: list[float]) -> float:

    if not scores:
        return 0.0

    return round(mean(scores), 4)
