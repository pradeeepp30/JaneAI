"""Fetch only public C2PA SDK fixtures for reproducible local integration tests."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

REVISION = "2b4495730ed83ab47549c1a888629958acbbc36d"
ROOT = Path(__file__).resolve().parents[1] / "results/phase2-c2pa"
FIXTURES = {
    "C.jpg":"4cbac1af485155f878d12a610da851c2938f2ce886189c61d9da7a0a43bd00b5",
    "files-for-reading-tests/CA.jpg":"e71bff58fc57640803e6e65f7534e2fb0c2f99018c85276cc14b30f04427cc76",
    "files-for-reading-tests/E-sig-CA.jpg":"20dc072a4c843d3b7d7cb4f4002fbb4d8f20d7ee859ca726f2458c1e0358a98c",
    "files-for-reading-tests/cloud.jpg":"e6ad9f51be5bb83f137322a3f260b5881738e3528aee208727e75b6daaba6092",
}


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, expected in FIXTURES.items():
        target = ROOT / Path(name).name
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
            continue
        url = f"https://raw.githubusercontent.com/contentauth/c2pa-python/{REVISION}/tests/fixtures/{name}"
        with urlopen(url, timeout=20) as response:
            content = response.read(500_000)
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"Unexpected fixture digest: {name}")
        target.write_bytes(content)


if __name__ == "__main__":
    main()
