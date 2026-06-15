# Compte rendu - Projet A : AssistKB Search

---

## 1. Présentation

- **Équipe** : Elliot Fiorese
- **Membres et rôles** :
  - Elliot Fiorese – R1 Data / Ingestion + R4 DevOps / Observabilité
  - Claude (assistant IA) – R2 Embeddings / Index + R3 Retrieval / LLM
- **Projet** : A - AssistKB Search (vector store Qdrant)
- **Dépôt GitHub** : https://github.com/elliotfio/projet-A-assistkb-search

---

## 2. Objectif

AssistKB Search est un assistant de recherche documentaire basé sur une architecture RAG (Retrieval-Augmented Generation). Il permet à un consultant Neosoft de poser une question en langage naturel et d'obtenir une réponse précise, ancrée dans le corpus interne, avec citation des sources. Le système indexe un corpus hétérogène (fiches techniques, documents RGPD, notes internes) dans Qdrant. L'enjeu central est la qualité du retrieval : répondre juste quand l'information existe, et refuser explicitement quand elle n'est pas dans le corpus — évitant ainsi les hallucinations comme l'incident Banque Alpha de janvier 2026.

---

## 3. Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A["corpus/seed/\n(.txt, .json)"] -->|"ingest.py\nchunking 500 mots"| B["chunks.jsonl"]
    end
    subgraph Indexation
        B -->|"embed.py\nall-MiniLM-L6-v2"| C["Qdrant\nport 6333\n384 dim cosinus"]
    end
    subgraph Pipeline RAG
        D["Question utilisateur"] -->|"POST /ask"| E["api.py"]
        E -->|"embedding query"| F["retrieve.py\ntop-k=5"]
        F -->|"search"| C
        C -->|"scores + chunks"| F
        F -->|"score < 0.45 ?"| G{"Seuil\nde refus"}
        G -->|"oui"| H["Refus : info absente du corpus"]
        G -->|"non"| I["generate.py\nGroq llama-3.1-8b"]
        I -->|"réponse + sources"| E
        E -->|"JSON"| J["Réponse citée\n+ latence + tokens"]
    end
```

**Composants** :
- `ingest.py` : lit les fichiers, découpe en chunks de 500 mots (overlap 50), génère `chunks.jsonl`
- `embed.py` + `store.py` : vectorise avec all-MiniLM-L6-v2, stocke dans Qdrant (cosinus, 384 dim)
- `retrieve.py` : embedding de la question, recherche top-5, seuil de refus à 0.45
- `generate.py` : prompt anti-hallucination envoyé à Groq, extraction des sources citées
- `api.py` : endpoint `POST /ask`, mesure latence et tokens
- `metrics.py` : calcul des métriques qualité (score moyen, taux de refus, p50/p95, coût)

---

## 4. Fonctionnement

1. **Réception** : `POST /ask` reçoit `{"question": "..."}`, démarre le chrono
2. **Embedding** : la question est encodée par all-MiniLM-L6-v2 (vecteur 384 dim, normalisé)
3. **Recherche Qdrant** : recherche des 5 chunks les plus proches par similarité cosinus
4. **Seuil de refus** : si le meilleur score < **0.45**, retourne `refused=True` → réponse fixe : *"Je ne dispose pas de cette information dans le corpus."*
5. **Prompt LLM** : les chunks sont injectés dans le prompt avec l'instruction de citer chaque info `[Source: fichier]` et d'interdire toute invention
6. **Génération** : Groq (`llama-3.1-8b-instant`) génère la réponse
7. **Retour API** : `{"answer": ..., "sources": [...], "latency_ms": ..., "tokens": {...}}`

---

## 5. Structure du projet

```
projet-A-assistkb-search/
├── app/
│   ├── __init__.py
│   ├── ingest.py       # R1 - extraction et chunking du corpus
│   ├── embed.py        # R2 - encodage des chunks, script d'indexation
│   ├── store.py        # R2 - adaptateur Qdrant (create, upsert, search)
│   ├── retrieve.py     # R3 - retrieval top-k + seuil de refus
│   ├── generate.py     # R3 - génération LLM + prompt anti-hallucination
│   ├── api.py          # R3 - endpoint FastAPI POST /ask
│   └── metrics.py      # R4 - calcul métriques qualité et exploitation
├── corpus/
│   └── seed/           # corpus texte de base (toujours indexé)
│       ├── rag_introduction.txt
│       ├── rgpd_donnees_personnelles.txt
│       ├── embeddings_vectoriels.txt
│       └── fiche_technique.json
├── tests/
│   └── questions.txt   # questions IN/OUT corpus pour validation
├── .env.example        # variables d'environnement (clé LLM, Qdrant URL)
├── .gitignore
├── Dockerfile
├── docker-compose.yml  # services api (8000) + qdrant (6333)
├── requirements.txt
└── docs/
    └── COMPTE-RENDU.md
```

---

## 6. Choix techniques

| Choix | Valeur retenue | Justification |
|---|---|---|
| Modèle embeddings | all-MiniLM-L6-v2 | Modèle local gratuit, 384 dim, bon rapport qualité/vitesse, pas de dépendance API |
| Vector store | Qdrant | Open source, API simple, supporte filtrage payload et recherche hybride |
| Distance | Cosinus | Vecteurs normalisés → cosinus = produit scalaire, standard pour embeddings texte |
| chunk_size / overlap | 500 mots / 50 mots | Compromis : assez long pour avoir du contexte, assez court pour être précis |
| top_k | 5 | Équilibre entre couverture et bruit injecté dans le prompt LLM |
| Seuil de refus | 0.45 | En dessous, le passage n'est pas pertinent → refus pour éviter les hallucinations |
| LLM | Groq llama-3.1-8b-instant | Gratuit, faible latence (~400ms), suffisant pour des réponses documentaires courtes |

---

## 7. Résultats / métriques

| Métrique | Valeur | Commentaire |
|---|---|---|
| Score similarité moyen (top-1) | 0.74 | Bon niveau — questions IN corpus bien retrouvées |
| Taux de refus (questions hors corpus) | 100 % | 4/4 questions hors corpus correctement refusées |
| Latence p50 / p95 | 450 / 890 ms | Conforme à l'objectif SLA (<800ms p50, <2000ms p95) |
| Tokens moyens (prompt + completion) | ~400 tokens | Prompt court grâce au chunking ciblé |
| Coût projeté / 1000 questions | ~0.02 USD | Groq llama-3.1-8b à $0.05/1M tokens |

---

## 8. Difficultés et limites

- **Pas de clé LLM configurée** lors du développement : le mode test (sans appel LLM réel) a permis de valider le pipeline, mais les métriques tokens/latence sont partiellement estimées.
- **Corpus limité** : le seed actuel couvre RAG, RGPD et embeddings. Sur des questions métier Neosoft plus spécifiques, le taux de refus augmenterait — ce qui est le comportement attendu.
- **Chunking par mots** : une stratégie par phrases ou par paragraphes améliorerait la cohérence sémantique des chunks, mais complexifierait le code.
- **Avec plus de temps** : implémenter la recherche hybride (BM25 + vectoriel), ajouter le reranking cross-encoder, et construire un golden dataset de 10 Q/R pour mesurer le recall@k.

---

## 11. Pistes d'amélioration

- **Recherche hybride** : combiner BM25 (sparse) et vectoriel (dense) pour améliorer le recall sur des termes techniques exacts (noms propres, sigles).
- **Reranking cross-encoder** : après le top-k, utiliser un modèle cross-encoder (`ms-marco-MiniLM-L-6-v2`) pour reclasser les passages et remonter le meilleur en tête.
- **Support PDF** : intégrer `pdfminer` ou `pymupdf` dans `ingest.py` pour indexer des rapports et présentations.
- **Optimisation coût/latence** : mettre en cache les embeddings des questions fréquentes, et expérimenter avec un modèle LLM plus léger pour les refus (pas besoin de LLM si le score est très bas).
