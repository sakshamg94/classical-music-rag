"""Generation: a grounded, refusal-aware prompt that returns structured output.

The generator is instructed to answer *only* from the retrieved context and to
return "None" when the context does not support an answer. Few-shot examples
(including a refusal example) calibrate that behavior — models follow
*demonstrated* behavior more reliably than described behavior.

Output is a JSON object with short and long answers, parsed defensively.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from .config import Settings
from .retrieve import Retrieved

FEW_SHOT = [
    {
        "question": "Which town is closely associated with the composer's life?",
        "short_answer": "Thiruvaiyaru",
        "long_answer": ("The composer spent much of his life in Thiruvaiyaru, a town on the "
                        "banks of the Kaveri river, which remains central to his legacy."),
    },
    {
        # short can be None even when a real long answer exists
        "question": "What is the broad significance of the melakarta system?",
        "short_answer": "None",
        "long_answer": ("The melakarta system is a framework that organizes parent scales from "
                        "which derived (janya) ragas are generated."),
    },
    {
        # fully unsupported -> both None
        "question": "What car did the composer drive?",
        "short_answer": "None",
        "long_answer": "None",
    },
]

SYSTEM_PROMPT = (
    "You are a question-answering assistant for a corpus of encyclopedia articles.\n"
    "You will receive context snippets followed by a question.\n\n"
    "Respond with ONLY a JSON object with exactly two keys:\n"
    '  "short_answer": a few-word answer (entity/date/phrase) or "None".\n'
    '  "long_answer": a fuller answer grounded in the context, or "None".\n\n'
    "Rules:\n"
    "- Use ONLY information present in the context. Do not use outside knowledge.\n"
    "- If the context lacks the answer, set both fields to \"None\". Never guess.\n"
    "- A question may have a long answer but no single short answer (short=\"None\").\n"
    "- Output the JSON object only, no markdown fences.\n\n"
    "Examples:\n\n"
    + "\n\n".join(
        f"Question: {ex['question']}\n"
        + json.dumps({"short_answer": ex["short_answer"], "long_answer": ex["long_answer"]})
        for ex in FEW_SHOT
    )
)


@dataclass
class Answer:
    short_answer: str
    long_answer: str


def _client(settings: Settings):
    from openai import OpenAI
    return OpenAI(api_key=settings.api_key, base_url=settings.base_url)


def build_context(snippets: list[Retrieved]) -> str:
    return "\n\n".join(
        f"[Snippet {i+1}] (page: {s.page}, section: {s.section})\n{s.text}"
        for i, s in enumerate(snippets)
    )


def generate_answer(query: str, snippets: list[Retrieved], settings: Settings) -> Answer:
    if not settings.has_credentials:
        raise RuntimeError("generate_answer needs RAG_API_KEY.")
    client = _client(settings)
    user = f"Context snippets:\n\n{build_context(snippets)}\n\nQuestion: {query}"
    resp = client.chat.completions.create(
        model=settings.llm_model,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": user}],
        temperature=0.0,
        max_tokens=600,
        extra_headers=json.loads(settings.extra_headers_json or "{}"),
    )
    return _parse(resp.choices[0].message.content.strip())


def _parse(raw: str) -> Answer:
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw[raw.find("{"): raw.rfind("}") + 1]
    try:
        obj = json.loads(raw)
        return Answer(
            short_answer=str(obj.get("short_answer", "None")).strip(),
            long_answer=str(obj.get("long_answer", "None")).strip(),
        )
    except (json.JSONDecodeError, ValueError):
        return Answer(short_answer="None", long_answer=raw)
