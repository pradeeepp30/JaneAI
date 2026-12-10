"""Remove server-side credentials from diagnostic strings before publication."""
import os
import re


def safe_error(error):
    text = str(error)
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACEHUB_API_TOKEN"):
        value = os.environ.get(key)
        if value:
            text = text.replace(value, "[redacted]")
    text = re.sub(r"hf_[a-zA-Z0-9]{8,}|(?i:Bearer)\s+[\w.\-]+", "[redacted]", text)
    text = re.sub(r"(https?://[^\s?]+)\?[^\s]+", r"\1?[redacted]", text)
    return text[:1500]
