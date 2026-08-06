#!/usr/bin/env python3
"""Download, clean, tokenize, and record the three adaptation corpora."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import tiktoken

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_sms_text, strip_gutenberg_boilerplate


SOURCES = {
    "alice": {
        "title": "Alice's Adventures in Wonderland",
        "url": "https://www.gutenberg.org/cache/epub/11/pg11.txt",
        "license": "Project Gutenberg; public domain in the USA",
    },
    "art_of_war": {
        "title": "The Art of War (Lionel Giles translation, text only)",
        "url": "https://www.gutenberg.org/cache/epub/17405/pg17405.txt",
        "license": "Project Gutenberg; public domain in the USA",
    },
}


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    request = urllib.request.Request(url, headers={"User-Agent": "llm-domain-study/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        destination.write_bytes(response.read())


def prepare(root: Path, token_budget: int) -> dict[str, object]:
    raw_dir = root / "data" / "raw"
    prepared_dir = root / "data" / "prepared"
    prepared_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = tiktoken.get_encoding("gpt2")
    manifest: dict[str, object] = {
        "tokenizer": "gpt2",
        "requested_token_budget": token_budget,
        "corpora": {},
    }

    texts: dict[str, str] = {}
    for name, source in SOURCES.items():
        raw_path = raw_dir / f"{name}.txt"
        download(str(source["url"]), raw_path)
        raw_text = raw_path.read_text(encoding="utf-8-sig")
        texts[name] = strip_gutenberg_boilerplate(raw_text)

    sms_path = root / "sms_spam_collection" / "SMSSpamCollection.tsv"
    if not sms_path.exists():
        raise FileNotFoundError(f"Missing local SMS corpus: {sms_path}")
    texts["sms"] = load_sms_text(sms_path)

    for name, text in texts.items():
        all_tokens = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
        selected_tokens = all_tokens[:token_budget]
        selected_text = tokenizer.decode(selected_tokens)
        output_path = prepared_dir / f"{name}.txt"
        output_path.write_text(selected_text, encoding="utf-8")
        source = SOURCES.get(name)
        manifest["corpora"][name] = {
            "title": source["title"] if source else "SMS Spam Collection",
            "source": source["url"] if source else str(sms_path.relative_to(root)),
            "license": source["license"] if source else "See sms_spam_collection/readme",
            "available_tokens": len(all_tokens),
            "selected_tokens": len(selected_tokens),
            "prepared_file": str(output_path.relative_to(root)),
        }

    manifest_path = prepared_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--token-budget", type=int, default=15_000)
    parser.add_argument(
        "--root", type=Path, default=PROJECT_ROOT
    )
    args = parser.parse_args()
    manifest = prepare(args.root.resolve(), args.token_budget)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
