import base64
import logging
import mimetypes

from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama

from app.config import settings

logger = logging.getLogger(__name__)

vision_llm = ChatOllama(
    model=settings.vision_model,
    base_url=settings.ollama_base_url,
    temperature=0,
    num_ctx=2048,
    num_predict=256,
    keep_alive=0,
)

PROMPT = (
    "Analyze the image carefully using only visible information. "
    "Identify the chart or diagram type. "
    "Count the exact number of bars or categories if present. "
    "Transcribe every visible category label and numerical value. "
    "Identify the highest and lowest values. "
    "Do not invent labels, numbers, objects, or chart titles. "
    "If any information is unclear, explicitly state that it is unclear. "
    "Return a concise and factual description."
)


def caption_image(path: str) -> str:
    """Generate a text caption for an extracted image."""
    try:
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()

        mime_type = mimetypes.guess_type(path)[0] or "image/png"

        msg = HumanMessage(content=[
            {
                "type": "text",
                "text": PROMPT
            },
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:{mime_type};base64,{b64}"
                }
            }
        ])

        response = vision_llm.invoke([msg])

        return response.content.strip()

    except Exception:
        logger.exception("image_caption_failed path=%s", path)
        return ""