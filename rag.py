from typing import Literal, Optional
from pathlib import Path
import re, uuid, yaml, ollama, pymupdf
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from qdrant_client.models import (
    Distance, FieldCondition, Filter, MatchAny, MatchValue, PointStruct, VectorParams,
)
from ingest import extract_passages, qdrant_client
import figures, vision, rerank

COLLECTION = "maintidoc_text"
LLM = "qwen2.5:7b"
PROMPT_VERSION = "answer_v7"
MIN_SCORE = 0.40          # seuil de récupération texte (BGE-M3)
FIG_MIN_SCORE = 0.20      # seuil de récupération texte -> image (CLIP) : à calibrer
PHOTO_MIN_SCORE = 0.60    # seuil de similarité photo -> figure (CLIP) : à calibrer
SUPPORT_MIN = 0.45        # seuil de soutien phrase/passage : à calibrer
TOP_K = 5                 # candidats par moteur de recherche (sans reranker)
CANDIDATES_K = 20         # candidats texte reclassés quand un reranker est actif
CONTEXT_K = 6             # extraits transmis au LLM après fusion
RRF_K = 60                # constante de la Reciprocal Rank Fusion
MAX_FIGURES = 4           # figures affichées avec une réponse

class Citation(BaseModel):
    ref: int
    kind: Literal["texte", "figure"] = "texte"
    document_id: str
    page: int
    element_id: str

class Figure(BaseModel):
    element_id: str
    document_id: str
    page: int
    caption: str = ""
    cited: bool = False       # citée dans la réponse, ou seulement sur une page citée
    reason: str = ""          # pourquoi elle est affichée

class RagAnswer(BaseModel):
    status: Literal["answered", "needs_clarification", "no_source"]
    answer: str
    citations: list[Citation] = []
    figures: list[Figure] = []
    clarification_question: Optional[str] = None
    uncertainties: list[str] = []
    observation: Optional[str] = None       # ce que le VLM a vu (non sourcé)
    proposed_action: Optional[str] = None   # réservé à l'étape 3 (tickets)
    retrieved: list[str] = []
    support_trace: list[str] = []
    raw_llm: Optional[str] = None
    raw_vlm: Optional[str] = None
    prompt_version: str = PROMPT_VERSION
    model: str = LLM
    vision_model: Optional[str] = None
    vision_prompt_version: Optional[str] = None
    reranker: Optional[str] = None

_embedder = SentenceTransformer("BAAI/bge-m3", device="cuda").half()
_clip_text = SentenceTransformer(figures.TEXT_MODEL, device="cuda").half()
_client = qdrant_client()          # charge aussi .env
_reranker = rerank.from_env()

def set_reranker(name):
    """Change de reranker (None = aucun) ; utilisé par evaluate.py."""
    global _reranker
    _reranker = rerank.Reranker(name) if name else None

def reranker_name():
    return _reranker.name if _reranker else None
_system = yaml.safe_load(
    Path(f"prompts/{PROMPT_VERSION}.yaml").read_text(encoding="utf-8"))["system"]

def groups_filter(user_groups, *extra):
    return Filter(must=[FieldCondition(key="allowed_groups",
                                       match=MatchAny(any=list(user_groups))), *extra])

def as_hit(point, kind):
    p = point.payload
    return {"kind": kind, "document_id": p["document_id"], "page": p["page"],
            "element_id": p["element_id"], "text": p.get("text", ""),
            "caption": p.get("caption", ""), "score": point.score}

def retrieve_text(question, user_groups, limit=TOP_K):
    vec = _embedder.encode(question, normalize_embeddings=True).tolist()
    hits = _client.query_points(
        COLLECTION, query=vec, limit=limit, query_filter=groups_filter(user_groups),
    ).points
    return [as_hit(h, "texte") for h in hits if h.score >= MIN_SCORE]

def retrieve_figures(question, user_groups):
    """Recherche texte -> image avec l'encodeur CLIP multilingue."""
    if not _client.collection_exists(figures.COLLECTION):
        return []
    vec = _clip_text.encode(question, normalize_embeddings=True).tolist()
    hits = _client.query_points(
        figures.COLLECTION, query=vec, limit=TOP_K, query_filter=groups_filter(user_groups),
    ).points
    return [as_hit(h, "figure") for h in hits if h.score >= FIG_MIN_SCORE]

def rrf_fuse(*rankings):
    """Reciprocal Rank Fusion : score = somme de 1 / (RRF_K + rang) sur chaque liste."""
    fused, items = {}, {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            key = hit["element_id"]
            fused[key] = fused.get(key, 0.0) + 1.0 / (RRF_K + rank)
            items.setdefault(key, hit)
    order = sorted(fused, key=fused.get, reverse=True)
    return [dict(items[k], rrf=fused[k]) for k in order]

def retrieve_figures_by_photo(image, user_groups):
    """Recherche image -> image : figures des manuels qui ressemblent à la photo."""
    if not _client.collection_exists(figures.COLLECTION):
        return []
    vec = figures.image_model().encode([image], normalize_embeddings=True)[0].tolist()
    hits = _client.query_points(
        figures.COLLECTION, query=vec, limit=TOP_K, query_filter=groups_filter(user_groups),
    ).points
    return [as_hit(h, "figure") for h in hits if h.score >= PHOTO_MIN_SCORE]

def rank(question, user_groups, *extra_rankings):
    """Classement complet : recherche texte + image, fusion RRF, puis reranker éventuel
    sur les candidats qui ont du texte (passages, légendes et OCR des figures)."""
    limit = CANDIDATES_K if _reranker else TOP_K
    text_hits = retrieve_text(question, user_groups, limit)
    fig_hits = retrieve_figures(question, user_groups)
    fused = rrf_fuse(text_hits, fig_hits, *extra_rankings)
    if _reranker:
        textual = [h for h in fused if h["text"].strip()][:CANDIDATES_K]
        ids = {h["element_id"] for h in textual}
        fused = _reranker.rerank(question, textual) + [
            h for h in fused if h["element_id"] not in ids]
    return fused

def retrieve(question, user_groups, *extra_rankings):
    fused = rank(question, user_groups, *extra_rankings)
    # une figure sans légende ni texte lu ne peut rien soutenir : pas dans le contexte
    return [h for h in fused if h["text"].strip()][:CONTEXT_K], fused

def page_figures(pages, user_groups):
    """Figures autorisées présentes sur les pages (document, page) données."""
    if not pages or not _client.collection_exists(figures.COLLECTION):
        return []
    page_conds = [Filter(must=[
        FieldCondition(key="document_id", match=MatchValue(value=d)),
        FieldCondition(key="page", match=MatchValue(value=p))]) for d, p in pages]
    flt = groups_filter(user_groups)
    flt.should = page_conds
    pts, _ = _client.scroll(figures.COLLECTION, scroll_filter=flt,
                            limit=MAX_FIGURES, with_payload=True)
    return [p.payload for p in pts]

def get_figure(element_id, user_groups):
    """Payload de la figure si l'utilisateur y a droit, sinon None."""
    if not _client.collection_exists(figures.COLLECTION):
        return None
    pts, _ = _client.scroll(
        figures.COLLECTION, limit=1, with_payload=True,
        scroll_filter=groups_filter(
            user_groups, FieldCondition(key="element_id", match=MatchValue(value=element_id))),
    )
    return pts[0].payload if pts else None

def index_pdf(pdf_path, allowed_groups):
    try:
        passages = list(
            extract_passages(pdf_path, allowed_groups=tuple(allowed_groups))
        )
    except (pymupdf.FileDataError, ValueError) as error:
        raise ValueError("Le PDF est invalide, protégé ou illisible.") from error

    if not passages:
        raise ValueError("Le PDF ne contient aucun texte exploitable à indexer.")

    if not _client.collection_exists(COLLECTION):
        _client.create_collection(
            COLLECTION,
            vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
        )

    vectors = _embedder.encode(
        [passage["text"] for passage in passages],
        batch_size=16,
        normalize_embeddings=True,
    )
    points = [
        PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, passage["element_id"])),
            vector=vector.tolist(),
            payload=passage,
        )
        for passage, vector in zip(passages, vectors)
    ]
    _client.upsert(COLLECTION, points=points)
    return len(points)

def index_pdf_figures(pdf_path, allowed_groups):
    """Indexe les figures d'un PDF importé (réutilise le client Qdrant de l'API)."""
    return len(figures.index_figures(pdf_path, allowed_groups, _client))

def call_llm(user_msg):
    resp = ollama.chat(
        model=LLM,
        messages=[{"role": "system", "content": _system},
                  {"role": "user", "content": user_msg}],
        options={"temperature": 0, "num_ctx": 4096},
    )
    return resp["message"]["content"].strip()

def split_sentences(text):
    # ne coupe pas avant un marqueur [n] qui suit un point
    parts = re.split(r"(?<=[.!?])\s+(?!\[\d+\])|\n+", text)
    return [p.strip() for p in parts if p and p.strip()]

def verify_citations(text, hits):
    """Garde les phrases dont au moins une citation est proche de l'extrait cité."""
    kept_sentences, kept_refs, trace = [], set(), []
    p_vecs = {}                      # chaque extrait cité n'est encodé qu'une fois
    for s in split_sentences(text):
        refs = sorted({int(n) for n in re.findall(r"\[(\d+)\]", s)
                       if 1 <= int(n) <= len(hits)})
        clean = re.sub(r"\s*\[\d+\]", "", s).strip(" :-")
        if not refs or len(clean) < 25:
            continue
        s_vec = _embedder.encode(clean, normalize_embeddings=True).astype("float32")
        ok = []
        for r in refs:
            if r not in p_vecs:
                p_vecs[r] = _embedder.encode(hits[r-1]["text"],
                                             normalize_embeddings=True).astype("float32")
            score = float(s_vec @ p_vecs[r])
            verdict = "ok" if score >= SUPPORT_MIN else "rejeté"
            trace.append(f"[{r}] {score:.2f} {verdict} : {clean[:60]}")
            if score >= SUPPORT_MIN:
                ok.append(r)
        if ok:
            kept_sentences.append(clean + " " + "".join(f"[{r}]" for r in ok))
            kept_refs.update(ok)
    return kept_sentences, sorted(kept_refs), trace

def describe(hit):
    if hit["kind"] == "figure":
        return f"figure, document {hit['document_id']}, page {hit['page']}"
    return f"document {hit['document_id']}, page {hit['page']}"

def collect_figures(hits, refs, user_groups):
    """Figures citées, puis figures des pages citées (droits vérifiés)."""
    shown, seen = [], set()
    for i in refs:
        h = hits[i-1]
        if h["kind"] == "figure" and h["element_id"] not in seen:
            seen.add(h["element_id"])
            shown.append(Figure(element_id=h["element_id"], document_id=h["document_id"],
                                page=h["page"], caption=h["caption"], cited=True,
                                reason="citée"))
    pages = sorted({(hits[i-1]["document_id"], hits[i-1]["page"]) for i in refs})
    for p in page_figures(pages, user_groups):
        if p["element_id"] not in seen and len(shown) < MAX_FIGURES:
            seen.add(p["element_id"])
            shown.append(Figure(element_id=p["element_id"], document_id=p["document_id"],
                                page=p["page"], caption=p.get("caption", ""),
                                reason="sur une page citée"))
    return shown

def answer_from(question, hits, fused, user_groups, observation=None, extra=None):
    """Génère et vérifie une réponse à partir des extraits fusionnés."""
    extra = dict(extra or {}, reranker=reranker_name())
    retrieved = [f"{h['kind']} {h['document_id']} p.{h['page']} "
                 f"({h['score']:.2f}, rrf {h['rrf']:.4f}"
                 + (f", rerank {h['rerank']:.2f}" if "rerank" in h else "") + ")"
                 for h in fused]
    no_source = RagAnswer(
        status="no_source", retrieved=retrieved,
        answer="Les sources accessibles ne permettent pas de répondre de façon sourcée.",
        **extra)
    if not hits:
        return no_source

    context = "\n\n".join(
        f"[{i}] ({describe(h)})\n{h['text']}" for i, h in enumerate(hits, start=1))
    prompt = f"EXTRAITS :\n{context}\n\n"
    if observation:
        prompt += ("OBSERVATION DE LA PHOTO (décrite automatiquement, non vérifiée ; "
                   "ce n'est pas un extrait, ne la cite jamais, sers-t'en seulement pour "
                   f"comprendre la question) :\n{observation}\n\n")
    prompt += f"QUESTION : {question}"

    def is_special(t):
        return "AUCUNE_SOURCE" in t or t.upper().startswith("CLARIFICATION:")

    def too_thin(t):
        # pas de marqueur, ou texte quasi vide une fois les marqueurs retirés
        return (not re.search(r"\[\d+\]", t)) or len(re.sub(r"\[\d+\]", "", t).strip()) < 25

    text = call_llm(prompt)
    if not is_special(text) and too_thin(text):
        text = call_llm(prompt + "\n\nRappel : rédige une réponse en phrases complètes "
                                 "et termine chaque phrase par un numéro d'extrait entre "
                                 "crochets, par exemple [1]. Ne réponds pas avec des numéros seuls.")

    if text.upper().startswith("CLARIFICATION:"):
        return RagAnswer(status="needs_clarification", retrieved=retrieved,
                         answer="Une précision est nécessaire pour répondre.",
                         clarification_question=text.split(":", 1)[1].strip(), **extra)

    if "AUCUNE_SOURCE" in text:
        no_source.raw_llm = text
        return no_source

    sentences, refs, trace = verify_citations(text, hits)
    if not refs:
        no_source.raw_llm = text
        no_source.support_trace = trace
        return no_source

    total = len([s for s in split_sentences(text) if re.search(r"\[\d+\]", s)])
    dropped = total - len(sentences)
    answer = "\n".join(sentences)
    if dropped > 0:
        answer += (f"\n\n(Réponse partielle : {dropped} élément(s) de la réponse générée "
                   f"n'ont pas pu être rattachés aux sources et ont été retirés.)")

    citations = [Citation(ref=i, kind=hits[i-1]["kind"],
                          document_id=hits[i-1]["document_id"],
                          page=hits[i-1]["page"],
                          element_id=hits[i-1]["element_id"]) for i in refs]
    return RagAnswer(status="answered", answer=answer, citations=citations,
                     figures=collect_figures(hits, refs, list(user_groups)),
                     retrieved=retrieved, support_trace=trace, **extra)

def ask(question, user_groups=("technicien",)):
    hits, fused = retrieve(question, list(user_groups))
    return answer_from(question, hits, fused, list(user_groups))

DEFAULT_PHOTO_QUESTION = ("Que montre cette photo et quelles informations des manuels "
                          "s'y rapportent ?")
DEFAULT_CLARIFICATION = ("Je n'arrive pas à identifier l'équipement sur la photo. Pouvez-vous "
                         "photographier la plaque signalétique ou préciser le modèle ?")

def ask_with_photo(question, image_bytes, user_groups=("technicien",)):
    """Photo (+ question facultative) -> réponse sourcée ou demande de clarification.
    Appels au modèle : 1 VLM + au plus 2 LLM."""
    user_groups = list(user_groups)
    image, jpeg = vision.prepare_image(image_bytes)          # ValueError si invalide
    analysis, raw = vision.analyze_photo(jpeg, question)
    extra = {"observation": analysis.summary() or None,
             "uncertainties": analysis.uncertainties,
             "raw_vlm": raw, "vision_model": vision.VLM,
             "vision_prompt_version": vision.VISION_PROMPT_VERSION}

    # figures des manuels qui ressemblent à la photo : affichées, jamais une preuve
    similar = retrieve_figures_by_photo(image, user_groups)

    if not analysis.identifiable:
        result = RagAnswer(
            status="needs_clarification",
            answer="L'équipement n'a pas pu être identifié avec certitude sur la photo.",
            clarification_question=analysis.clarification_question or DEFAULT_CLARIFICATION,
            **extra)
    else:
        query = " ".join(x for x in (question, analysis.search_query,
                                     analysis.equipment, analysis.brand_model) if x)
        hits, fused = retrieve(query, user_groups, similar)
        result = answer_from(question or DEFAULT_PHOTO_QUESTION, hits, fused, user_groups,
                             observation=analysis.summary(), extra=extra)

    seen = {f.element_id for f in result.figures}
    for h in similar:
        if h["element_id"] not in seen and len(result.figures) < MAX_FIGURES:
            seen.add(h["element_id"])
            result.figures.append(Figure(
                element_id=h["element_id"], document_id=h["document_id"], page=h["page"],
                caption=h["caption"], reason="ressemble à la photo (non confirmé)"))
    return result
