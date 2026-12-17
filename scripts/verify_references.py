#!/usr/bin/env python3
"""Verify that all documentation and diagram URLs are registered in docs/citations.json
and optionally test live HTTP reachability."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

import httpx

ROOT = Path(__file__).resolve().parents[1]
CITATIONS_PATH = ROOT / "docs" / "citations.json"

URL_PATTERN = re.compile(r"https?://[^\s)>\"'`\]]+")

ALLOWED_BOILERPLATE_PREFIXES = (
    "http://www.w3.org/2000/svg",
    "https://fonts.googleapis.com/",
    "https://fonts.gstatic.com/",
    "http://localhost",
    "http://127.0.0.1",
)

# Academic publishers (IEEE Xplore, ACM DL, AIP) frequently return 403 to scripted HTTP
# clients even when the DOI redirect itself is genuine. Only permit 403 after resolving
# from doi.org to one of these publisher domains.
BOT_PROTECTED_PUBLISHER_HOSTS = (
    "ieeexplore.ieee.org",
    "dl.acm.org",
    "pubs.aip.org",
    "www.ams.org",
)

SCAN_TARGETS = [
    ROOT / "README.md",
    ROOT / "docs",
    ROOT / "diagrams",
]


def load_citations(path: Path = CITATIONS_PATH) -> dict[str, dict]:
    """Load citations keyed by id from docs/citations.json."""
    data = json.loads(path.read_text(encoding="utf-8"))
    citations = data.get("citations", [])
    by_id: dict[str, dict] = {}
    for entry in citations:
        cid = entry["id"]
        if cid in by_id:
            raise ValueError(f"Duplicate citation id: {cid}")
        by_id[cid] = entry
    return by_id


def normalize_url(url: str) -> str:
    """Strip trailing punctuation commonly attached in prose."""
    return url.rstrip(".,;:")


def iter_doc_files() -> list[Path]:
    """Collect markdown and HTML diagram files to audit."""
    files: list[Path] = []
    for target in SCAN_TARGETS:
        if target.is_file():
            files.append(target)
        elif target.is_dir():
            for ext in ("*.md", "*.html"):
                files.extend(sorted(target.rglob(ext)))
    return files


def audit_registered_urls(citations: dict[str, dict]) -> tuple[list[str], set[str]]:
    """Return (errors, unique_external_urls) across all scanned docs and diagrams."""
    registered_urls = {normalize_url(item["url"]) for item in citations.values()}
    errors: list[str] = []
    found_urls: set[str] = set()

    for file_path in iter_doc_files():
        text = file_path.read_text(encoding="utf-8")
        rel = file_path.relative_to(ROOT)
        for match in URL_PATTERN.findall(text):
            url = normalize_url(match)
            if any(url.startswith(prefix) for prefix in ALLOWED_BOILERPLATE_PREFIXES):
                continue
            found_urls.add(url)
            if url not in registered_urls:
                errors.append(f"{rel}: unregistered external URL -> {url}")

        for ref_id in re.findall(r"\[ref:([a-z0-9-]+)\]", text):
            if ref_id not in citations:
                errors.append(f"{rel}: unknown citation reference [ref:{ref_id}]")

    for cid, entry in citations.items():
        url = entry.get("url", "")
        if not url.startswith("https://"):
            errors.append(f"citations.json[{cid}]: URL must use https:// -> {url}")

    return errors, found_urls


def check_urls_online(urls: list[str], timeout: float = 25.0) -> list[str]:
    """Check live HTTP reachability for every URL with HEAD then GET fallback."""
    failures: list[str] = []
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }
    with httpx.Client(follow_redirects=True, timeout=timeout, headers=headers) as client:
        for url in sorted(urls):
            try:
                resp = client.head(url)
                if resp.status_code in (403, 405) or resp.status_code >= 400:
                    resp = client.get(url)
                resolved_host = urlparse(str(resp.url)).hostname or ""
                if resp.status_code == 403 and any(
                    resolved_host == h or resolved_host.endswith(f".{h}")
                    for h in BOT_PROTECTED_PUBLISHER_HOSTS
                ):
                    print(
                        f"[ok-doi] DOI resolved to bot-protected publisher {resolved_host}: {url}"
                    )
                elif resp.status_code >= 400:
                    failures.append(f"HTTP {resp.status_code} (resolved {resp.url}): {url}")
                else:
                    print(f"[ok]   HTTP {resp.status_code}: {url}")
            except httpx.HTTPError as exc:
                failures.append(f"ERROR ({exc.__class__.__name__}: {exc}): {url}")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify citations and external links.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="Only validate against citations.json")
    mode.add_argument("--online", action="store_true", help="Also verify live HTTP reachability")
    args = parser.parse_args(argv)

    citations = load_citations()
    errors, found_urls = audit_registered_urls(citations)
    print(f"Loaded {len(citations)} citations; scanned {len(found_urls)} unique external URLs.")

    if errors:
        for err in errors:
            print(f"[fail] {err}", file=sys.stderr)
        return 1

    if args.online:
        all_urls = sorted({item["url"] for item in citations.values()} | found_urls)
        online_failures = check_urls_online(all_urls)
        if online_failures:
            for err in online_failures:
                print(f"[fail] {err}", file=sys.stderr)
            return 1

    print("All citation and reference checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
