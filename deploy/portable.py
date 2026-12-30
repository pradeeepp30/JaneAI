"""Apply the audited Linux-only changes to the image copy, never the checkout."""
import hashlib
import json
from pathlib import Path


def transform(name, text):
    changes = json.loads(Path(__file__).with_suffix(".json").read_text())[name]
    if hashlib.sha256(text.encode()).hexdigest() != changes["before"]:
        raise ValueError(f"Review container compatibility changes for {name}")
    lines = text.splitlines(keepends=True)
    for start, end, replacement in reversed(changes["edits"]):
        lines[start:end] = replacement
    result = "".join(lines)
    if hashlib.sha256(result.encode()).hexdigest() != changes["after"]:
        raise ValueError(f"Unexpected container source for {name}")
    compile(result, name, "exec")
    return result


FILES = ("src/api/advanced_edits.py", "src/api/local_edits.py", "src/models/edit_ensemble.py")
if __name__ == "__main__":
    if Path.cwd() != Path("/app") or not Path("/opt/venv/bin/python").exists():
        raise RuntimeError("Image build only")
    for name in FILES:
        path = Path(name)
        path.write_text(transform(name, path.read_text(encoding="utf8")), encoding="utf8")
