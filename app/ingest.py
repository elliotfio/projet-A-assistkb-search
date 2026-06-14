"""
Ingestion du corpus : lecture des fichiers, découpage en chunks, export JSONL.
Formats supportés : .txt, .json
# TODO: ajouter support PDF avec pdfminer ou pymupdf plus tard
"""

import json
import os
import uuid
from pathlib import Path


CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))


def read_file(path: Path) -> str:
    """Lit un fichier texte ou JSON et retourne le contenu brut."""
    txt = ""
    if path.suffix == ".txt":
        txt = path.read_text(encoding="utf-8", errors="ignore")
    elif path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        # data.gouv renvoie souvent {"records": [...]} ou une liste directe
        if isinstance(data, list):
            parts = []
            for item in data:
                if isinstance(item, dict):
                    parts.append(" ".join(str(v) for v in item.values()))
                else:
                    parts.append(str(item))
            txt = "\n".join(parts)
        elif isinstance(data, dict):
            # on concatène toutes les valeurs texte trouvées
            txt = _flatten_dict(data)
    return txt.strip()


def _flatten_dict(d, sep=" ") -> str:
    parts = []
    for v in d.values():
        if isinstance(v, str):
            parts.append(v)
        elif isinstance(v, (list, dict)):
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, dict):
                        parts.append(_flatten_dict(item))
                    elif isinstance(item, str):
                        parts.append(item)
            else:
                parts.append(_flatten_dict(v))
    return sep.join(parts)


def chunk_text(text: str, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP) -> list[str]:
    """Découpe le texte en chunks de `size` mots avec recouvrement."""
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i : i + size]
        chunks.append(" ".join(chunk))
        i += size - overlap
    return chunks


def ingest_corpus(corpus_dir: str, output_path: str) -> int:
    """
    Parcourt corpus_dir, extrait le texte, découpe en chunks,
    écrit dans output_path (JSONL). Retourne le nb de chunks produits.
    """
    corpus_path = Path(corpus_dir)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with open(out, "w", encoding="utf-8") as f:
        for file in sorted(corpus_path.rglob("*")):
            if file.suffix not in (".txt", ".json"):
                continue
            txt = read_file(file)
            if not txt:
                continue

            doc_type = file.suffix.lstrip(".")
            chunks = chunk_text(txt)

            for pos, chunk in enumerate(chunks):
                record = {
                    "chunk_id": str(uuid.uuid4()),
                    "source": str(file.relative_to(corpus_path)),
                    "type": doc_type,
                    "position": pos,
                    "text": chunk,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1

    print(f"[ingest] {count} chunks écrits dans {out}")
    return count


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    ingest_corpus("corpus/seed", "corpus/chunks.jsonl")
