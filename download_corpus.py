"""Download the corpus PDFs into data/ (the PDFs are not stored in the repository)."""
import sys

import requests

import config

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; personal-rag-project)"}


def main() -> int:
    config.DATA_DIR.mkdir(exist_ok=True)
    all_ok = True

    for filename, info in config.DOCUMENTS.items():
        target = config.DATA_DIR / filename
        if target.exists():
            print(f"[skip]     {filename} already exists")
            continue

        print(f"[download] {info['title']}")
        try:
            response = requests.get(info["url"], headers=HEADERS, timeout=60)
            response.raise_for_status()
        except requests.RequestException as exc:
            print(f"  failed: {exc}")
            print(f"  -> download it manually from {info['url']} and save it as data/{filename}")
            all_ok = False
            continue

        if not response.content.startswith(b"%PDF"):
            print("  the response is not a PDF file")
            print(f"  -> download it manually from {info['url']} and save it as data/{filename}")
            all_ok = False
            continue

        target.write_bytes(response.content)
        print(f"  saved {target.name} ({len(response.content) / 1024:.0f} KB)")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
