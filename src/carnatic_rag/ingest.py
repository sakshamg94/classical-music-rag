"""Ingestion: fetch Wikipedia articles and split them into retrievable chunks.

Design decisions (see README for the reasoning):
  * We use the MediaWiki API to get clean *wikitext*, not scraped HTML. The API
    is stable, returns structured markup, and avoids navigation/footer noise.
  * Chunking is *structure-aware*: we split on section headings, which respect
    the author's own organization of the material. Each chunk keeps a link back
    to its page and section so we can cite sources and expand to parent context.
  * Boilerplate sections (References, External links, ...) are dropped before
    indexing — they hurt retrieval precision and waste the generator's context.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import unquote

import mwparserfromhell
import requests

WIKI_API = "https://en.wikipedia.org/w/api.php"

SKIP_SECTIONS = {
    "references", "external links", "see also", "notes", "further reading",
    "bibliography", "sources", "citations", "footnotes", "gallery",
    "discography", "filmography", "awards and honours", "awards",
}

MIN_CHUNK_CHARS = 80


@dataclass
class Chunk:
    """One retrievable unit of text plus its provenance."""
    page: str
    url: str
    section: str
    text: str
    chunk_id: str = field(default="")

    def __post_init__(self) -> None:
        if not self.chunk_id:
            slug = re.sub(r"\W+", "_", f"{self.page}-{self.section}").strip("_").lower()
            self.chunk_id = slug[:80]


def url_to_title(url: str) -> str:
    """'https://en.wikipedia.org/wiki/Tyagaraja' -> 'Tyagaraja'."""
    return unquote(url.rsplit("/", 1)[-1]).replace("_", " ")


def fetch_wikitext(title: str, timeout: int = 30) -> str:
    """Return raw wikitext for a page title via the MediaWiki API."""
    params = {
        "action": "query",
        "prop": "revisions",
        "titles": title,
        "rvslots": "*",
        "rvprop": "content",
        "format": "json",
        "formatversion": "2",
    }
    resp = requests.get(WIKI_API, params=params, timeout=timeout,
                        headers={"User-Agent": "carnatic-rag/1.0 (research)"})
    resp.raise_for_status()
    page = resp.json()["query"]["pages"][0]
    if "revisions" not in page:
        raise ValueError(f"No content returned for title {title!r}")
    return page["revisions"][0]["slots"]["main"]["content"]


def split_sections(wikitext: str) -> dict[str, str]:
    """Split wikitext into {heading: plain_text}. The lead is keyed 'Lead'.

    Note: mwparserfromhell returns nested sections, so a parent section's text
    includes its children. We keep only *leaf-level* headings here by taking the
    deepest heading per section, which avoids the duplicate-text problem that
    inflates an index and biases retrieval toward repeated passages.
    """
    wikicode = mwparserfromhell.parse(wikitext)
    sections = wikicode.get_sections(include_lead=True, include_headings=True, flat=True)
    out: dict[str, str] = {}
    for section in sections:
        headings = section.filter_headings()
        key = headings[0].title.strip_code().strip() if headings else "Lead"
        # Remove the heading node(s) from the section before flattening, so the
        # body text never contains the heading itself. More robust than slicing
        # the first line off strip_code() output.
        body = section
        for h in headings:
            try:
                body.remove(h)
            except ValueError:
                pass
        text = body.strip_code().strip()
        if text:
            # de-duplicate if a heading recurs across the page (keep the longest)
            if key not in out or len(text) > len(out[key]):
                out[key] = text
    return out


def build_corpus(urls: list[str]) -> list[Chunk]:
    """Fetch every URL and return a flat list of cleaned, chunked sections."""
    corpus: list[Chunk] = []
    for url in urls:
        title = url_to_title(url)
        sections = split_sections(fetch_wikitext(title))
        for section_name, text in sections.items():
            if section_name.lower() in SKIP_SECTIONS:
                continue
            if len(text) < MIN_CHUNK_CHARS:
                continue
            corpus.append(Chunk(page=title, url=url, section=section_name, text=text))
    return corpus
