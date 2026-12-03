import os, sys, json, uuid
from pathlib import Path
import pymupdf
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, PointIdsList

COLLECTION = "maintidoc_text"
DOCS_DIR = Path("data/docs")
DEFAULT_GROUPS = ("technicien", "responsable")
PERMISSIONS = {"feuille de route": ("responsable",)}   # mot-clé du nom de fichier -> groupes

def qdrant_client():
    """Serveur Qdrant si QDRANT_URL est défini (docker compose up -d), sinon
    stockage local ./qdrant_data (un seul processus à la fois dans ce mode)."""
    load_dotenv()
    url = os.getenv("QDRANT_URL", "").strip()
    return QdrantClient(url=url) if url else QdrantClient(path="./qdrant_data")

def groups_for(filename):
    for key, groups in PERMISSIONS.items():
        if key in filename.lower():
            return groups
    return DEFAULT_GROUPS

def groups_file(pdf_path):
    """Fichier qui mémorise les groupes d'un PDF importé : <nom>.pdf.groups.json"""
    pdf_path = Path(pdf_path)
    return pdf_path.with_name(pdf_path.name + ".groups.json")

def save_groups(pdf_path, groups):
    groups_file(pdf_path).write_text(json.dumps(list(groups)), encoding="utf-8")

def load_groups(pdf_path):
    """Groupes enregistrés à l'import s'ils existent, sinon règle par nom de fichier."""
    f = groups_file(pdf_path)
    if f.exists():
        groups = json.loads(f.read_text(encoding="utf-8"))
        if isinstance(groups, list) and groups:
            return tuple(groups)
    return groups_for(Path(pdf_path).name)

def chunk_text(text, size=1000, overlap=150):
    """Découpe un texte en passages de ~size caractères avec chevauchement."""
    text = " ".join(text.split())          # nettoie les retours à la ligne
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks

def extract_passages(pdf_path, version="1.0", equipment_type="general",
                     allowed_groups=("technicien", "responsable")):
    doc_id = pdf_path.stem
    with pymupdf.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf, start=1):
            for i, chunk in enumerate(chunk_text(page.get_text())):
                if len(chunk.strip()) < 30:   # ignore les passages vides
                    continue
                yield {
                    "text": chunk,
                    "document_id": doc_id,
                    "version": version,
                    "page": page_num,
                    "element_id": f"{doc_id}_p{page_num}_c{i}",
                    "equipment_type": equipment_type,
                    "allowed_groups": list(allowed_groups),
                }

def main():
    model = SentenceTransformer("BAAI/bge-m3", device="cuda")
    model.half()                              # fp16 pour ménager la VRAM
    client = qdrant_client()

    if not client.collection_exists(COLLECTION):
        client.create_collection(
            COLLECTION,
            vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
        )

    keep_ids = set()
    for pdf_path in sorted(DOCS_DIR.glob("*.pdf")):
        passages = list(extract_passages(pdf_path, allowed_groups=load_groups(pdf_path)))
        if not passages:
            print(f"{pdf_path.name} : aucun texte exploitable")
            continue
        vectors = model.encode([p["text"] for p in passages],
                               batch_size=16, normalize_embeddings=True)
        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, p["element_id"])),
                vector=v.tolist(),
                payload=p,
            )
            for p, v in zip(passages, vectors)
        ]
        client.upsert(COLLECTION, points=points)
        keep_ids.update(p.id for p in points)
        print(f"{pdf_path.name} : {len(points)} passages indexés")

    # supprime les passages de PDF retirés ou raccourcis (fantômes)
    stale, offset = [], None
    while True:
        pts, offset = client.scroll(COLLECTION, limit=256, offset=offset, with_payload=False)
        stale += [p.id for p in pts if str(p.id) not in keep_ids]
        if offset is None:
            break
    if stale:
        client.delete(COLLECTION, points_selector=PointIdsList(points=stale))
    print(f"{len(stale)} passages obsolètes supprimés ; total dans l'index : "
          f"{client.count(COLLECTION).count}")

if __name__ == "__main__":
    main()
