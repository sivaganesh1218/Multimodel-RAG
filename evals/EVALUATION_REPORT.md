
# Multimodal RAG Evaluation Report

## 1. Evaluation Environment

- Language: Python 3.10
- API Framework: FastAPI
- Orchestration: LangChain
- Vector Database: ChromaDB
- Embedding Model: all-MiniLM-L6-v2
- Text LLM: Qwen2.5 1.5B
- Vision Model: Moondream
- Model Runtime: Ollama
- Hardware: Intel Core i5-1135G7, 8 GB RAM
- Chunk Size: 1000 characters
- Chunk Overlap: 150 characters
- Top K: 5
- Minimum Similarity: 0.20

## 2. Evaluation Dataset

Total Questions: 20

- Text Questions: 7
- Table Questions: 7
- Multi-page Questions: 2
- Unanswerable Questions: 4

The benchmark uses one six-page learning document.

## 3. RAG Quality Metrics

| Metric | Result |
|---|---|
| Request Success Rate | 100% |
| Average Keyword Coverage | 90.92% |
| Hit Rate@5 | 100% |
| Page Recall@5 | 100% |
| Mean Reciprocal Rank | 0.9688 |
| Citation Precision Score | 50% |
| Citation Recall | 46.88% |
| Rejection Accuracy (Rescored) | 100% |
| Unanswerable Rejection Rate (Rescored) | 100% |
| False Rejection Rate | 0% |

## 4. Performance Metrics

| Metric | Result |
|---|---|
| Average Client Latency | 4237.11 ms |
| Average Server Latency | 4223.59 ms |
| P50 Client Latency | 4856.99 ms |
| P95 Client Latency | 6584.75 ms |
| Minimum Client Latency | 24.73 ms |
| Maximum Client Latency | 7575.88 ms |
| Sequential Throughput | 0.236 requests/sec |
| Total Evaluation Duration | 84.76 seconds |

## 5. Retrieval Optimization

Implemented cosine similarity filtering and
early rejection of insufficiently relevant queries.

A previously tested out-of-context question showed
server-side latency decreasing from 23345.4 ms
to 142.6 ms, representing an observed reduction
of approximately 99.39%.

This is a single-query comparison, not an aggregate
controlled benchmark.

## 6. Image Evaluation

Image extraction, caption generation, embedding,
storage and retrieval were functionally successful.

However, the local vision model generated inaccurate
chart descriptions.

Experimental EasyOCR testing detected all seven
percentage values but did not reliably extract
the seven category labels.

OCR was not integrated into the final pipeline.

## 7. Summarization Evaluation

Implemented adaptive single-pass and map-reduce
summarization based on document context size.

| Version | Latency | LLM Calls |
|---|---|---|
| V1 | 108.40 s | 3 |
| V2 | 142.18 s | 3 |
| V3 | 51.85 s | 1 |

Observed latency reduction versus V1: 52.17%.
Observed LLM call reduction: 66.67%.

The final summary covered all major sections,
but citation errors and truncation remained.

## 8. Evaluation Methodology

- Deterministic keyword matching
- Page-level retrieval evaluation
- Mean Reciprocal Rank
- Page-level citation evaluation
- Rule-based rejection detection
- Client and server latency measurements
- Offline rescoring

The original rejection accuracy was 95%.
One correctly rejected question was misclassified
by the evaluation logic.

After correcting the rejection detector, the saved
responses were rescored without additional LLM calls.

## 9. Known Limitations

- Evaluation dataset contains only one main document.
- Keyword coverage is not semantic answer accuracy.
- Citation generation is inconsistent.
- Local vision model can hallucinate chart details.
- Summarization may be truncated.
- Retrieval threshold requires broader validation.
- Rejection detection uses heuristic rules.
- Rescoring is not an independent held-out evaluation.
- Throughput was measured sequentially.
- No concurrent load testing has been performed.
- Image and summary evaluations are preliminary.
- Latency comparisons are not controlled repeated trials.

## 10. Future Improvements

- Larger and more diverse evaluation datasets
- Semantic answer correctness evaluation
- Citation verification
- Improved vision models
- OCR-assisted image understanding
- Hybrid search and reranking
- Token-aware context management
- Concurrent load testing
- Cloud deployment
