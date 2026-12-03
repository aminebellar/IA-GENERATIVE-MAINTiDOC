# MAINTiDOC — Étape 2 (en cours) : RAG multimodal

Assistant documentaire pour techniciens de maintenance : questions techniques,
réponses sourcées avec citations vérifiables, filtrage des documents par groupe d'accès.
Il ne pilote aucun équipement et ne remplace pas un technicien habilité.

## Architecture

PDF → PyMuPDF (extraction par page) → passages + métadonnées → BGE-M3 → Qdrant
Question → API FastAPI (jeton → groupes) → recherche filtrée → Qwen (Ollama) →
vérification des citations → réponse sourcée / abstention

Étape 2 : figures des PDF → PNG + légende + OCR (Tesseract) → CLIP → Qdrant (`maintidoc_images`).
Une question interroge les deux index (BGE-M3 pour le texte, CLIP multilingue pour les
images), les résultats sont fusionnés par Reciprocal Rank Fusion, puis le LLM peut citer
un passage ou une figure. Les figures citées et celles des pages citées sont affichées ;
l'image est servie par `GET /figures/{element_id}`, qui revérifie les droits du profil.

Photo : `POST /analyze` (photo + question facultative). La photo est vérifiée, réduite
à 1024 px et ré-encodée sans métadonnées, puis décrite en JSON par un VLM à poids ouverts
(`qwen2.5vl:3b` via Ollama, prompt `visual_analysis_v1`). Si l'équipement n'est pas
identifiable, l'assistant demande une clarification (plaque signalétique…). Sinon, la
description enrichit la recherche texte, la photo est comparée aux figures des manuels
(CLIP image -> image), puis le LLM répond en ne citant que les extraits ; l'observation
visuelle est affichée à part, comme non sourcée, avec les incertitudes. Budget : 1 appel
VLM + 2 appels LLM au plus. Qwen2.5-VL-7B a été écarté : il ne tient pas en VRAM sur une
RTX 3050 portable.

## Installation (Windows, Python 3.11)

    python -m venv venv
    .\venv\Scripts\Activate.ps1
    pip install torch --index-url https://download.pytorch.org/whl/cu124
    pip install -r requirements.txt
    ollama pull qwen2.5:7b
    ollama pull qwen2.5vl:3b

## Configuration

Copier `.env.exemple` en `.env` et renseigner deux jetons aléatoires :

    python -c "import secrets; print(secrets.token_urlsafe(24))"

Stockage Qdrant : par défaut, dossier local `./qdrant_data`. Dans ce mode, un seul
processus peut l'ouvrir à la fois (arrêter l'API avant `ingest.py`, `figures.py`,
`search.py`…). Pour lever cette contrainte, lancer `docker compose up -d` et ajouter
`QDRANT_URL=http://localhost:6333` dans `.env`, puis réindexer (`python ingest.py`).

## Utilisation

1. Pour indexer les documents initiaux, déposer les PDF dans `data/docs/` puis lancer `python ingest.py` et `python figures.py` (avant de démarrer l'API).
2. `uvicorn api:app --port 8000`
3. `streamlit run app.py` (dans un second terminal)
4. Depuis l'interface, ajouter d'autres PDF via « Ajouter un PDF au RAG » ; leur texte et leurs figures sont indexés sans arrêter l'API et sont accessibles au profil qui les a importés. Ce choix est enregistré dans `data/docs/<nom>.pdf.groups.json` et conservé si l'on relance `ingest.py` ou `figures.py`.

L'interface propose également des exemples de questions. Les PDF importés depuis l'interface sont limités à 25 Mo et les noms de fichiers déjà présents sont refusés (l'extension est normalisée en `.pdf`).

`ingest.py` supprime de l'index les passages des PDF retirés de `data/docs/` ou raccourcis.

## Fichiers

- `ingest.py` : extraction, découpage, métadonnées, embeddings, indexation
- `figures.py` : extraction des figures, légendes, OCR, indexation CLIP
- `rag.py` : recherche texte + image filtrée, fusion RRF, génération, vérification des citations, questions avec photo
- `vision.py` : préparation de la photo et analyse par le VLM (sortie Pydantic)
- `rerank.py` : reranker cross-encoder optionnel
- `evaluate.py`, `eval/questions.jsonl` : évaluation (recherche, bout en bout, accès)
- `build_rerank_dataset.py`, `review_dataset.py`, `train_reranker.py` : jeu d'adaptation et entraînement du reranker
- `api.py` : API FastAPI, authentification par jeton, journalisation minimale
- `app.py` : interface Streamlit
- `prompts/` : prompts versionnés (answer_v1 à answer_v7 ; v7 ajoute les figures) `visual_analysis_v1` et `dataset_question_v1`

## Évaluation et reranker (étape 2)

Reranker : facultatif, réglé par `RERANKER` dans `.env` (vide = aucun ; nom Hugging Face
ou dossier local, par ex. `models/reranker-adapte-v1`). Quand il est actif, 20 candidats
texte sont recherchés puis reclassés avec les descriptions de figures après la fusion RRF.

1. Questions annotées : compléter `eval/questions.jsonl` (une ligne JSON par question :
   `groups`, `question`, `expected` = pages attendues, vide si aucune source ne doit
   répondre ; `forbidden` = documents qui ne doivent jamais apparaître ; `photo` et
   `expected_status` en option). Objectif du cahier des charges : environ 40 questions texte,
   30 avec image, 20 sans source, 20 de contrôle d'accès.
2. `python evaluate.py --rerankers none,base` : Recall@5, nDCG@5, MRR@10 et fuites entre
   groupes ; ajouter `--e2e` pour le statut des réponses, les citations et la latence
   (médiane, p95). Résultats détaillés dans `eval/results/`.
3. Jeu d'adaptation : `python build_rerank_dataset.py generate --max 1500`, puis
   vérification humaine `python review_dataset.py`, puis
   `python build_rerank_dataset.py split` (train / val / test séparés par document).
4. `python train_reranker.py` → `models/reranker-adapte-v1` (+ métadonnées de version).
5. Comparaison des trois configurations sur le split de test :
   `python evaluate.py --dataset-test data/rerank/test.jsonl --rerankers none,base,models/reranker-adapte-v1`
   et sur les questions annotées : `python evaluate.py --rerankers none,base,models/reranker-adapte-v1`.

Ces scripts ouvrent Qdrant : arrêter l'API d'abord en mode local.

OCR des figures (optionnel) : installer Tesseract pour Windows avec le pack de langue
français, puis, s'il n'est pas dans le PATH, ajouter dans `.env` :
`TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe`. Sans Tesseract, seules les
légendes « Figure n » rendent une figure citable.

## Limites connues

- Les seuils `FIG_MIN_SCORE` (CLIP) et `SUPPORT_MIN` sont provisoires et doivent être calibrés sur un jeu de test.
- Le LLM ne voit pas les images : il ne cite une figure que pour sa légende ou son texte lu.
- L'observation du VLM n'est jamais une source : elle oriente la recherche et reste affichée comme non vérifiée. Une ressemblance photo/figure ne confirme pas un diagnostic.
- `PHOTO_MIN_SCORE` (similarité photo -> figure) est provisoire. Avec 4 Go de VRAM, Ollama alterne entre le VLM et le LLM : la première question avec photo est lente.

- La vérification des citations est un proxy de similarité, pas une preuve d'entailment.
- Des réponses sous forme de listes courtes peuvent être signalées comme partielles.
- Les jetons de démonstration ne remplacent pas une vraie authentification.
- Latence mesurée sur RTX 3050 portable avec Qwen 7B partiellement sur CPU : élevée à froid.
