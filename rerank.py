"""Reranker (cross-encoder) : reclasse les candidats texte et les descriptions de figures."""
import os
from sentence_transformers import CrossEncoder

BASE_RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"   # petit, multilingue

class Reranker:
    def __init__(self, name):
        self.name = name
        self.model = CrossEncoder(name, device="cuda", max_length=512)

    def scores(self, question, texts):
        if not texts:
            return []
        return [float(s) for s in
                self.model.predict([(question, t) for t in texts], batch_size=16)]

    def rerank(self, question, hits):
        """Trie les hits (dicts avec 'text') par score du cross-encoder."""
        scores = self.scores(question, [h["text"] for h in hits])
        ranked = [dict(h, rerank=s) for h, s in zip(hits, scores)]
        return sorted(ranked, key=lambda h: h["rerank"], reverse=True)

def from_env():
    """RERANKER dans .env : vide = sans reranker, sinon nom Hugging Face ou dossier local."""
    name = os.getenv("RERANKER", "").strip()
    return Reranker(name) if name else None
