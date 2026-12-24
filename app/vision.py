import base64
import logging

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from app.config import settings

logger = logging.getLogger(__name__)

vision_llm = ChatOpenAI(model=settings.llm_model, temperature=0,
                        max_retries=3, timeout=60)

PROMPT = (
    "Describe this image from a document for search retrieval. "
    "If it is a chart or graph, state the type, axes, trends and key numbers. "
    "If it is a diagram, explain the components and relationships. "
    "If it contains text, transcribe the important parts. Be factual and concise."
)


def caption_image(path: str) -> str:
    """Return a text caption, or "" if captioning fails (caller skips empty ones)."""
    try:
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        msg = HumanMessage(content=[
            {"type": "text", "text": PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ])
        return str(vision_llm.invoke([msg]).content).strip()
    except Exception:
        logger.exception("caption_failed path=%s", path)
        return ""