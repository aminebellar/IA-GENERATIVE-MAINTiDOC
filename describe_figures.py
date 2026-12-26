import uuid, ollama
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

VLM = "qwen2.5vl:3b"
SRC = "maintidoc_images"
DST = "maintidoc_figtext"

PROMPT = (
    "Décris cette figure en français, en 3 à 5 phrases : ce qu'elle représente, puis les "
    "textes et étiquettes lisibles, recopiés tels quels. Si un texte est illisible, écris "
    "'illisible'. N'invente aucune étiquette et n'ajoute aucune connaissance extérieure."
)

def describe(path, caption):
    msg = PROMPT + (f"\nLégende du document : {caption}" if caption else "")
    resp = ollama.chat(
        model=VLM,
        messages=[{"role": "user", "content": msg, "images": [path]}],
        options={"temperature": 0, "num_ctx": 4096},
    )
    return resp["message"]["content"].strip()

def main():
    client = QdrantClient(path="./qdrant_data")
    records, _ = client.scroll(SRC, limit=1000, with_payload=True)
    if not records:
        print("Aucune figure : lance d'abord figures.py")
        return

    # 1) toutes les descriptions d'abord (le VLM occupe la VRAM)
    items = []
    for rec in records:
        p = rec.payload
        desc = describe(p["image_path"], p["caption"])
        print(f"\n--- {p['element_id']}\n{desc}")
        items.append((p, desc))

    # 2) on libère le VLM, puis on encode avec BGE-M3
    try:
        ollama.chat(model=VLM, messages=[], keep_alive=0)
    except Exception:
        pass
    embedder = SentenceTransformer("BAAI/bge-m3", device="cuda").half()   # "cpu" si manque de VRAM
    texts = [(p["caption"] + " " + d).strip() for p, d in items]
    vecs = embedder.encode(texts, batch_size=8, normalize_embeddings=True)

    if client.collection_exists(DST):
        client.delete_collection(DST)
    client.create_collection(DST, vectors_config=VectorParams(size=1024, distance=Distance.COSINE))
    client.upsert(DST, points=[
        PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, p["element_id"] + "_desc")),
            vector=v.tolist(),
            payload={**p, "description": d, "kind": "observation_visuelle", "vlm": VLM},
        )
        for (p, d), v in zip(items, vecs)
    ])
    print(f"\n{len(items)} descriptions indexées dans {DST}")

if __name__ == "__main__":
    main()