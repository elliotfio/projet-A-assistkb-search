"""
Génération de réponse via Groq (llama-3.1-8b-instant) ou Gemini.
Prompt anti-hallucination : citations obligatoires, invention interdite.
"""

import os
import httpx
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GROQ_MODEL = "llama-3.1-8b-instant"

REFUSAL_MSG = "Je ne dispose pas de cette information dans le corpus."

SYSTEM_PROMPT = """Tu es un assistant documentaire. Tu réponds UNIQUEMENT à partir des passages fournis.
Règles strictes :
1. Chaque information doit être suivie de sa source entre crochets : [Source: nom_du_fichier]
2. Si les passages ne contiennent pas la réponse, réponds exactement : "Je ne dispose pas de cette information dans le corpus."
3. N'invente rien. N'extrapole pas. N'utilise pas tes connaissances générales.
4. Réponds en français."""


def _build_context(chunks: list[dict]) -> str:
    parts = []
    for c in chunks:
        parts.append(f"[Source: {c['source']}]\n{c['text']}")
    return "\n\n---\n\n".join(parts)


def generate(question: str, chunks: list[dict], refused: bool) -> dict:
    """
    Génère une réponse à partir des chunks récupérés.
    Retourne dict avec answer, sources, tokens.
    """
    if refused or not chunks:
        return {
            "answer": REFUSAL_MSG,
            "sources": [],
            "tokens": {"prompt": 0, "completion": 0},
        }

    context = _build_context(chunks)
    user_msg = f"Passages documentaires :\n{context}\n\nQuestion : {question}"

    if GROQ_API_KEY:
        return _call_groq(user_msg)
    elif GEMINI_API_KEY:
        return _call_gemini(user_msg)
    else:
        # pas de clé configurée : réponse de test
        return {
            "answer": f"[MODE TEST - pas de clé LLM] Passages trouvés : {len(chunks)}",
            "sources": list({c["source"] for c in chunks}),
            "tokens": {"prompt": 0, "completion": 0},
        }


def _call_groq(user_msg: str) -> dict:
    url = "https://api.groq.com/openai/v1/chat/completions"
    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.1,
        "max_tokens": 512,
    }
    resp = httpx.post(
        url,
        json=payload,
        headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    answer = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {})
    sources = _extract_sources(answer)
    return {
        "answer": answer,
        "sources": sources,
        "tokens": {
            "prompt": usage.get("prompt_tokens", 0),
            "completion": usage.get("completion_tokens", 0),
        },
    }


def _call_gemini(user_msg: str) -> dict:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={GEMINI_API_KEY}"
    payload = {
        "contents": [{"parts": [{"text": SYSTEM_PROMPT + "\n\n" + user_msg}]}],
        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 512},
    }
    resp = httpx.post(url, json=payload, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    answer = data["candidates"][0]["content"]["parts"][0]["text"]
    sources = _extract_sources(answer)
    return {
        "answer": answer,
        "sources": sources,
        "tokens": {"prompt": 0, "completion": 0},  # Gemini ne retourne pas les tokens ici
    }


def _extract_sources(answer: str) -> list[str]:
    import re
    found = re.findall(r"\[Source:\s*([^\]]+)\]", answer)
    return list(dict.fromkeys(found))  # dédoublonnage en gardant l'ordre
