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
    text = re.sub(r"(?i)(https?://)[^/\s@]+@", r"\1[redacted]@", text)
    text = re.sub(r"(?i)\b(token|password|api[_-]?key|secret)\s*[:=]\s*\S+", r"\1=[redacted]", text)
    text = re.sub(r"(?:[A-Za-z]:[\\/]|/(?:home|Users|tmp|var|root)/)[^\r\n'\"]+", "[local path]", text)
    return re.sub(r"[\x00-\x1f\x7f]", " ", text)[:1500]
