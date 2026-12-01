"""Fetch pinned FUSED + frozen semantic weights; never download Python at runtime.

About 4 GB total. Official FUSED source has no root license at the pinned
revision. Local research only; resolve redistribution rights before packaging.
"""
from __future__ import annotations
import sys
from pathlib import Path
import requests
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.models.fused import sha256_file, RELEASES, SEMANTIC_SHA
from src.models.registry import PROJECT_ROOT


def main():
    root=PROJECT_ROOT/'checkpoints/fused';root.mkdir(parents=True,exist_ok=True)
    entries=[('aonuzhdin/FUSED','b7dfe0cb2d2f8fc8fd9e6ebea5f7185cfa8e1af7',filename,sha) for filename,sha in RELEASES.values()]
    entries.append(('timm/convnext_xxlarge.clip_laion2b_soup','f25f8c3fd36fa4dc604e47abbd204d815e50a0b9','model.safetensors',SEMANTIC_SHA))
    for repo,revision,filename,expected in entries:
        path=root/filename
        if not path.exists():
            temporary=path.with_suffix(path.suffix+'.partial')
            with requests.get(f'https://huggingface.co/{repo}/resolve/{revision}/{filename}?download=true',stream=True,timeout=60) as response:
                response.raise_for_status()
                with temporary.open('wb') as target:
                    for chunk in response.iter_content(8*1024*1024):target.write(chunk)
            if sha256_file(temporary)!=expected:raise ValueError(f'FUSED checksum mismatch: {filename}')
            temporary.replace(path)
        if sha256_file(path)!=expected:raise ValueError(f'FUSED checksum mismatch: {filename}')
        print('Verified',filename,flush=True)


if __name__=='__main__':main()
