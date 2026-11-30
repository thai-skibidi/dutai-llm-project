"""Stream-extract article text from a Wikimedia pages-articles XML dump.

Usage:
  python3 src/data/extract_wiki.py <dump.xml.bz2> <out.txt> [--skip-titles titles.txt]

The dump is processed as a stream (constant memory). Each kept article is
written as:

  === <title> ===
  <cleaned text>

Wikitext cleanup removes templates, tables, links, references and markup.
"""
from __future__ import annotations

import argparse
import bz2
import html
import re
import sys

TITLE_RE = re.compile(rb"<title>(.*?)</title>", re.S)
TEXT_RE = re.compile(rb"<text[^>]*>(.*?)</text>", re.S)


def clean_wikitext(txt: str) -> str:
    # Remove comments
    txt = re.sub(r"<!--.*?-->", "", txt, flags=re.S)
    # Remove tables
    txt = re.sub(r"\{\|.*?\|\}", " ", txt, flags=re.S)
    # Remove templates {{...}} (non-greedy, one level)
    for _ in range(3):
        txt = re.sub(r"\{\{[^{}]*\}\}", " ", txt)
    # Remove <ref>...</ref> and <ref/>
    txt = re.sub(r"<ref[^>]*/>", " ", txt)
    txt = re.sub(r"<ref[^>]*>.*?</ref>", " ", txt, flags=re.S)
    # Remove other html-ish tags
    txt = re.sub(r"<[^>]+>", " ", txt)
    # External links -> keep the anchor text only
    txt = re.sub(r"\[https?://[^\s\]]+\s+([^\]]+)\]", r"\1", txt)
    txt = re.sub(r"\[https?://[^\s\]]+\]", " ", txt)
    # File/image links
    txt = re.sub(r"\[\[(?:File|Image|file|image):[^\]]+\]\]", " ", txt)
    # Internal links -> keep the anchor text
    txt = re.sub(r"\[\[[^\|\]]+\|([^\]]+)\]\]", r"\1", txt)
    txt = re.sub(r"\[\[([^\]]+)\]\]", r"\1", txt)
    # Section headers
    txt = re.sub(r"^\s*={2,6}\s*.*?\s*={2,6}\s*$", "\n", txt, flags=re.M)
    # List markers and stray markup
    txt = re.sub(r"^\s*[*#:;]+", "", txt, flags=re.M)
    txt = re.sub(r"''+", "", txt)
    # Collapse whitespace
    txt = re.sub(r"[ \t]+", " ", txt)
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    return txt.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("out")
    ap.add_argument("--skip-titles", default=None, help="file with article titles to exclude (one per line)")
    ap.add_argument("--min-len", type=int, default=200)
    args = ap.parse_args()

    skip = set()
    if args.skip_titles:
        with open(args.skip_titles) as f:
            skip = {line.strip() for line in f if line.strip()}

    n_pages = 0
    n_kept = 0
    with bz2.open(args.dump, "rb") as fin, open(args.out, "w", encoding="utf-8", errors="replace") as fout:
        buf = b""
        while True:
            chunk = fin.read(64 * 1024 * 1024)
            if not chunk:
                break
            buf += chunk
            while True:
                start = buf.find(b"<page>")
                end = buf.find(b"</page>")
                if start == -1 or end == -1 or end < start:
                    if start != -1:
                        buf = buf[start:]
                    else:
                        # drop everything before the last partial <page>
                        idx = buf.rfind(b"<page")
                        buf = buf[idx:] if idx != -1 else b""
                    break
                page = buf[start : end + len(b"</page>")]
                buf = buf[end + len(b"</page>") :]
                n_pages += 1
                m = TITLE_RE.search(page)
                title = m.group(1).decode("utf-8", "replace").strip() if m else ""
                if title in skip:
                    continue
                t = TEXT_RE.search(page)
                if not t:
                    continue
                txt = html.unescape(t.group(1).decode("utf-8", "replace"))
                txt = clean_wikitext(txt)
                if len(txt) < args.min_len:
                    continue
                fout.write(f"\n=== {title} ===\n{txt}\n")
                n_kept += 1
                if n_pages % 20000 == 0:
                    print(f"  pages={n_pages} kept={n_kept}", flush=True)
    print(f"DONE pages={n_pages} kept={n_kept}", flush=True)


if __name__ == "__main__":
    main()
