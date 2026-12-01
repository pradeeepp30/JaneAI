"""Download immutable, SHA256-verified DetectiveSAM/SAM2 release weights.

DetectiveSAM code is MIT; HF weight release metadata currently says 'other'.
This local research integration does not redistribute checkpoint files.
"""
from __future__ import annotations
import hashlib
import sys
from pathlib import Path
import requests

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.models.registry import PROJECT_ROOT

REVISION = "a90e147e985ef8f532d3b38d9319e494275201a9"
FILES = {
    "checkpoints/detective_sam_sota.pth":"0c7c33c4c4ddb82459bc2b6bbfdfd1003561e2714d02163b3daffb25ede4e1cf",
    "checkpoints/model_epoch22_batch999_score1.1114.pth":"898e64f831f6e7e4e8486c0f27b139cbaa44119c449fad2570ab4f6b331ef421",
    "sam2configs/sam2.1_hiera_base_plus.pt":"a2345aede8715ab1d5d31b4a509fb160c5a4af1970f199d9054ccfb746c004c5",
}


def main() -> None:
    root=PROJECT_ROOT/"checkpoints/detectivesam"
    for filename, expected in FILES.items():
        path=root/filename
        if not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            temporary=path.with_suffix(path.suffix+'.partial')
            with requests.get(f'https://huggingface.co/Gertlek/DetectiveSAM/resolve/{REVISION}/{filename}?download=true',stream=True,timeout=60) as response:
                response.raise_for_status()
                with temporary.open('wb') as target:
                    for chunk in response.iter_content(1024*1024):target.write(chunk)
            if hashlib.sha256(temporary.read_bytes()).hexdigest()!=expected:
                raise ValueError(f"Release checksum mismatch: {filename}")
            temporary.replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError(f"Release checksum mismatch: {filename}")
        print('Verified',filename,flush=True)


if __name__=='__main__':main()
