"""Offline, single-process container launcher. Never silently switch profiles."""
import os
from pathlib import Path
import torch
import uvicorn


def check():
    expected = os.environ["JANE_DEVICE"]
    if expected not in ("cpu", "cuda") or torch.cuda.is_available() != (expected == "cuda"):
        raise RuntimeError("PyTorch device differs from JANE_DEVICE. Check the image and device reservation.")
    if expected=="cuda" and os.getenv("JANE_DISABLE_FLASH")=="1":
        torch.backends.cuda.enable_flash_sdp(False)
    from deploy.readiness import check as check_models
    check_models()
    for directory in (Path("/app/checkpoints"), Path(os.environ["HF_HUB_CACHE"])):
        if not directory.is_dir() or not any(directory.iterdir()):
            raise RuntimeError(f"Missing offline model mount at {directory}")
    if not os.access(Path(os.environ["JANE_CASE_DB"]).parent, os.W_OK):
        raise RuntimeError("State directory must be writable by UID 10001")


if __name__ == "__main__":
    check()
    uvicorn.run("deploy.observed:app", host="127.0.0.1", port=8000, workers=1,
                proxy_headers=False, access_log=False)
