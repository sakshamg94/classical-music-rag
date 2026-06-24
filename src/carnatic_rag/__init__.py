"""carnatic_rag: an open-source RAG reference implementation focused on
evaluation infrastructure.

Public surface:
    build_corpus, Chunk            (ingest)
    Index                          (index)
    embed_texts                    (embed)
    retrieve, CrossEncoderReranker (retrieve)
    generate_answer                (generate)
    search, pretty, SearchResult   (search)
    load_settings                  (config)
    CARNATIC_URLS                  (the demo corpus)
"""
from .config import Settings, load_settings
from .embed import embed_texts
from .generate import Answer, generate_answer
from .index import BM25, Index
from .ingest import Chunk, build_corpus, fetch_wikitext, url_to_title
from .retrieve import CrossEncoderReranker, Retrieved, passes_filters, retrieve
from .search import SearchResult, Source, pretty, search

# Curated demo corpus: Carnatic composers (Person), regions (Location), and
# ragas / janya ragas. Chosen for entity density so the hard filters are
# demonstrable. Max 20 pages.
CARNATIC_URLS = [
    # The Trinity + major vocalists (Person / Location / Year rich)
    "https://en.wikipedia.org/wiki/Tyagaraja",
    "https://en.wikipedia.org/wiki/Muthuswami_Dikshitar",
    "https://en.wikipedia.org/wiki/Shyama_Shastri",
    "https://en.wikipedia.org/wiki/M._S._Subbulakshmi",
    "https://en.wikipedia.org/wiki/G._N._Balasubramaniam",
    "https://en.wikipedia.org/wiki/T._M._Krishna",
    "https://en.wikipedia.org/wiki/Semmangudi_Srinivasa_Iyer",
    "https://en.wikipedia.org/wiki/M._D._Ramanathan",
    # Connective theory / overview pages
    "https://en.wikipedia.org/wiki/Carnatic_music",
    "https://en.wikipedia.org/wiki/Melakarta",
    "https://en.wikipedia.org/wiki/Janya",
    "https://en.wikipedia.org/wiki/Raga",
    # Ragas + janya ragas
    "https://en.wikipedia.org/wiki/Mayamalavagowla",
    "https://en.wikipedia.org/wiki/Shankarabharanam_(raga)",
    "https://en.wikipedia.org/wiki/Kalyani_(raga)",
    "https://en.wikipedia.org/wiki/Todi_(raga)",
    "https://en.wikipedia.org/wiki/Kharaharapriya",
    "https://en.wikipedia.org/wiki/Bhairavi_(Carnatic)",
    "https://en.wikipedia.org/wiki/Mohanam",
    "https://en.wikipedia.org/wiki/Thiruvaiyaru",
]

__all__ = [
    "Settings", "load_settings", "embed_texts", "Answer", "generate_answer",
    "BM25", "Index", "Chunk", "build_corpus", "fetch_wikitext", "url_to_title",
    "CrossEncoderReranker", "Retrieved", "passes_filters", "retrieve",
    "SearchResult", "Source", "pretty", "search", "CARNATIC_URLS",
]
