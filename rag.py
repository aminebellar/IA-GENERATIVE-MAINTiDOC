from typing import Literal, Optional
from pathlib import Path
import re, yaml, ollama
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchAny

TEXT_COLLECTION = "maintidoc_text"
FIG_COLLECTION = "maintidoc_figtext"
LLM = "qwen2.5:7b"
PROMPT_VERSION = "answer_v8"
MIN_SCORE = 0.40          # seuil de récupération (texte et descriptions de figures)
SUPPORT_MIN = 0.45        # seuil de soutien phrase/passage : à calibrer
RRF_K = 60
TOP_TEXT, TOP_FIG, TOP_FINAL = 6, 3, 5

class Citation(BaseModel):
    ref: int
    kind: Literal["texte", "figure"]
    document_id: str
    page: int
    element_id: str

class RagAnswer(BaseModel):
    status: Literal["answered", "needs_clarification", "no_source"]
    answer: str
    citations: list[Citation] = []
    clarification_question: Optional[str] = None
    retrieved: list[str] = []
    support_trace: list[str] = []
    raw_llm: Optional[str] = None
    prompt_version: str = PROMPT_VERSION
    model: str = LLM

_embedder = SentenceTransformer("BAAI/bge-m3", device="cuda").half()
_client = QdrantClient(path="./qdrant_data")
_system = yaml.safe_load(
    Path(f"prompts/{PROMPT_VERSION}.yaml").read_text(encoding="utf-8"))["system"]

def _search(collection, vec, groups, limit):
    if not _client.collection_exists(collection):
        return []
    hits = _client.query_points(
        collection, query=vec, limit=limit,
        query_filter=Filter(must=[FieldCondition(
            key="allowed_groups", match=MatchAny(any=groups))]),
    ).points
    return [h for h in hits if h.score >= MIN_SCORE]

def retrieve(question, groups):
    """Recherche texte + figures, fusion RRF, droits appliqués avant la récupération."""
    vec = _embedder.encode(question, normalize_embeddings=True).tolist()
    fused = {}
    for kind, hits in (("texte", _search(TEXT_COLLECTION, vec, groups, TOP_TEXT)),
                       ("figure", _search(FIG_COLLECTION, vec, groups, TOP_FIG))):
        for rank, h in enumerate(hits, start=1):
            key = (kind, h.payload["element_id"])
            c = fused.setdefault(key, {"kind": kind, "payload": h.payload,
                                       "score": h.score, "rrf": 0.0})
            c["rrf"] += 1.0 / (RRF_K + rank)
    cands = sorted(fused.values(), key=lambda c: c["rrf"], reverse=True)[:TOP_FINAL]
    for c in cands:
        p = c["payload"]
        c["text"] = p["text"] if c["kind"] == "texte" else f"{p['caption']} {p['description']}".strip()
    return cands

def call_llm(user_msg):
    resp = ollama.chat(
        model=LLM,
        messages=[{"role": "system", "content": _system},
                  {"role": "user", "content": user_msg}],
        options={"temperature": 0, "num_ctx": 4096},
    )
    return resp["message"]["content"].strip()

def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+(?!\[\d+\])|\n+", text)
    return [p.strip() for p in parts if p and p.strip()]

def verify_citations(text, cands):
    """Garde les phrases dont au moins une citation est proche du passage cité."""
    kept_sentences, kept_refs, trace = [], set(), []
    for s in split_sentences(text):
        refs = sorted({int(n) for n in re.findall(r"\[(\d+)\]", s)
                       if 1 <= int(n) <= len(cands)})
        clean = re.sub(r"\s*\[\d+\]", "", s).strip(" :-")
        if not refs or len(clean) < 25:
            continue
        s_vec = _embedder.encode(clean, normalize_embeddings=True).astype("float32")
        ok = []
        for r in refs:
            p_vec = _embedder.encode(cands[r-1]["text"],
                                     normalize_embeddings=True).astype("float32")
            score = float(s_vec @ p_vec)
            verdict = "ok" if score >= SUPPORT_MIN else "rejeté"
            trace.append(f"[{r}] {score:.2f} {verdict} : {clean[:60]}")
            if score >= SUPPORT_MIN:
                ok.append(r)
            if ok:
                only_figs = all(cands[r-1]["kind"] == "figure" for r in ok)
                tag = " (observation visuelle)" if only_figs else ""
                kept_sentences.append(clean + tag + " " + "".join(f"[{r}]" for r in ok))
                kept_refs.update(ok)
    return kept_sentences, sorted(kept_refs), trace

def format_context(cands):
    parts = []
    for i, c in enumerate(cands, start=1):
        p = c["payload"]
        label = "FIGURE (description automatique)" if c["kind"] == "figure" else "TEXTE"
        parts.append(f"[{i}] {label} - document {p['document_id']}, page {p['page']}\n{c['text']}")
    return "\n\n".join(parts)

def ask(question, user_groups=("technicien",)):
    cands = retrieve(question, list(user_groups))
    retrieved = [f"{c['kind']} {c['payload']['document_id']} p.{c['payload']['page']} ({c['score']:.2f})"
                 for c in cands]
    no_source = RagAnswer(
        status="no_source", retrieved=retrieved,
        answer="Les sources accessibles ne permettent pas de répondre de façon sourcée.")
    if not cands:
        return no_source

    prompt = f"EXTRAITS :\n{format_context(cands)}\n\nQUESTION : {question}"

    def is_special(t):
        return "AUCUNE_SOURCE" in t or t.upper().startswith("CLARIFICATION:")

    def too_thin(t):
        return (not re.search(r"\[\d+\]", t)) or len(re.sub(r"\[\d+\]", "", t).strip()) < 25

    text = call_llm(prompt)
    if not is_special(text) and too_thin(text):
        text = call_llm(prompt + "\n\nRappel : rédige une réponse en phrases complètes "
                                 "et termine chaque phrase par un numéro d'extrait entre "
                                 "crochets, par exemple [1]. Ne réponds pas avec des numéros seuls.")

    if text.upper().startswith("CLARIFICATION:"):
        return RagAnswer(status="needs_clarification", retrieved=retrieved,
                         answer="Une précision est nécessaire pour répondre.",
                         clarification_question=text.split(":", 1)[1].strip())

    if "AUCUNE_SOURCE" in text:
        no_source.raw_llm = text
        return no_source

    sentences, refs, trace = verify_citations(text, cands)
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

    citations = [Citation(ref=i, kind=cands[i-1]["kind"],
                          document_id=cands[i-1]["payload"]["document_id"],
                          page=cands[i-1]["payload"]["page"],
                          element_id=cands[i-1]["payload"]["element_id"]) for i in refs]
    return RagAnswer(status="answered", answer=answer, citations=citations,
                     retrieved=retrieved, support_trace=trace)