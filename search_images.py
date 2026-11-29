import sys
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchAny

question = sys.argv[1]
groups = sys.argv[2:] or ["technicien"]

model = SentenceTransformer("sentence-transformers/clip-ViT-B-32-multilingual-v1", device="cuda")
client = QdrantClient(path="./qdrant_data")

vec = model.encode(question, normalize_embeddings=True).tolist()
hits = client.query_points(
    "maintidoc_images", query=vec, limit=5,
    query_filter=Filter(must=[FieldCondition(key="allowed_groups", match=MatchAny(any=groups))]),
).points

for h in hits:
    p = h.payload
    print(f"[{h.score:.3f}] {p['document_id']} p.{p['page']} ({p['element_id']})")
    print(f"   légende : {p['caption'] or '(aucune)'}")
    print(f"   fichier : {p['image_path']}\n")