
import logging
import time

from langchain_ollama import ChatOllama

from app.config import settings
from app.exceptions import DocumentNotFoundError, LLMError
from app.vectorstore import vectorstore

logger = logging.getLogger(__name__)

# --------------------------------------------------
# LLM configuration
# --------------------------------------------------

llm = ChatOllama(
    model=settings.ollama_model,
    base_url=settings.ollama_base_url,
    temperature=0,
    num_ctx=4096,
    num_predict=512,
    repeat_penalty=1.2,
)
# Conservative character budgets for the local model.
SINGLE_PASS_CHARS = 8000
BATCH_CHARS = 4000
REDUCE_CHARS = 6000


# --------------------------------------------------
# Summarization prompts
# --------------------------------------------------

SUMMARY_PROMPT = """
Summarize the document below in 150 to 200 words.

Rules:
- Use only information from the document.
- Cover every major section.
- Include important facts and table information.
- Mention each key concept only once.
- Do not create new table names or numbers.
- Add supporting page numbers like (p.3).
- Stop when the summary is complete.

Format:

Overview:
Write two sentences.

Key Points:
Write 5 to 8 concise bullet points.

Document:
"""


MAP_PROMPT = """
Extract the important information from this section
of a document.

Preserve:
- Key concepts
- Names, numbers and dates
- Important table values
- Steps and processes
- Original page references

Use concise bullet points.
Avoid repetition and unsupported information.
Keep the output within approximately 150 words.

Document section:
"""


REDUCE_PROMPT = """
Combine the following partial document summaries
into one coherent final summary.

Rules:
1. Remove duplicate information.
2. Preserve important facts and numerical values.
3. Include important information from all sections.
4. Retain supported page citations.
5. Do not introduce new information.
6. Complete the summary without unnecessary repetition.

Use this structure:

Overview:
Key Points:
Important Details:

Keep the final summary within approximately 250 words.

Partial summaries:
"""


# --------------------------------------------------
# Helper: Build bounded batches
# --------------------------------------------------

def build_batches(
    pieces: list[str],
    max_chars: int,
) -> list[str]:

    batches = []
    current = ""

    for piece in pieces:

        # Handle unusually large individual pieces.
        for offset in range(0, len(piece), max_chars):

            part = piece[offset:offset + max_chars]

            if current and len(current) + len(part) > max_chars:
                batches.append(current)
                current = ""

            current += part

    if current:
        batches.append(current)

    return batches


# --------------------------------------------------
# Main summarization function
# --------------------------------------------------

def summarize_document(doc_id: str) -> str:

    start = time.perf_counter()
    llm_calls = 0

    # Retrieve all indexed chunks for the document.
    data = vectorstore.get(where={"doc_id": doc_id})

    items = sorted(
        zip(data["documents"], data["metadatas"]),
        key=lambda x: (
            x[1]["page"],
            x[1]["type"],
            x[1].get("chunk_index", 0),
        ),
    )

    if not items:
        raise DocumentNotFoundError(
            f"No document with id {doc_id}"
        )

    # Preserve page numbers and content types.
    pieces = [
        f"[p.{meta['page']} | {meta['type']}]\n{text}\n\n"
        for text, meta in items
    ]

    full_context = "".join(pieces)

    logger.info(
        "summary_started doc_id=%s chunks=%d context_chars=%d",
        doc_id,
        len(items),
        len(full_context),
    )

    try:

        # Track each LLM invocation.
        def generate(prompt: str) -> str:
            nonlocal llm_calls

            llm_calls += 1
            call_start = time.perf_counter()

            response = llm.invoke(prompt)

            latency_ms = round(
                (time.perf_counter() - call_start) * 1000,
                1,
            )

            logger.info(
                "summary_llm_call doc_id=%s call=%d latency_ms=%.1f",
                doc_id,
                llm_calls,
                latency_ms,
            )

            if response.response_metadata.get("done_reason") == "length":
                logger.warning(
                    "summary_output_truncated doc_id=%s call=%d",
                    doc_id,
                    llm_calls,
                )

            return response.content.strip()

        # ------------------------------------------
        # Strategy 1: Single-pass summarization
        # ------------------------------------------

        if len(full_context) <= SINGLE_PASS_CHARS:

            strategy = "single_pass"

            summary = generate(
                SUMMARY_PROMPT + full_context
            )

        # ------------------------------------------
        # Strategy 2: Map-reduce summarization
        # ------------------------------------------

        else:

            strategy = "map_reduce"

            batches = build_batches(
                pieces,
                BATCH_CHARS,
            )

            partials = [
                generate(MAP_PROMPT + batch)
                for batch in batches
            ]

            logger.info(
                "summary_map_done doc_id=%s batches=%d",
                doc_id,
                len(batches),
            )

            # Hierarchical reduction for large documents.
            while len("\n\n".join(partials)) > REDUCE_CHARS:

                previous_size = len("\n\n".join(partials))

                reduce_batches = build_batches(
                    [partial + "\n\n" for partial in partials],
                    REDUCE_CHARS,
                )

                partials = [
                    generate(REDUCE_PROMPT + batch)
                    for batch in reduce_batches
                ]

                new_size = len("\n\n".join(partials))

                # Prevent an infinite reduction loop.
                if new_size >= previous_size:
                    raise RuntimeError(
                        "Summary reduction did not reduce context size."
                    )

            summary = generate(
                REDUCE_PROMPT + "\n\n".join(partials)
            )

        total_ms = round(
            (time.perf_counter() - start) * 1000,
            1,
        )

        logger.info(
            "summary_done doc_id=%s strategy=%s "
            "llm_calls=%d total_ms=%.1f",
            doc_id,
            strategy,
            llm_calls,
            total_ms,
        )

        return summary

    except Exception as exc:

        logger.exception(
            "summary_failed doc_id=%s",
            doc_id,
        )

        raise LLMError(
            "Summarization failed. Please retry."
        ) from exc
