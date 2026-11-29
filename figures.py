import re, uuid
from pathlib import Path
import pymupdf
from PIL import Image
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from ingest import DOCS_DIR, groups_for
from qdrant_client.models import Distance, VectorParams, PointStruct, PointIdsList

COLLECTION = "maintidoc_images"
FIG_DIR = Path("data/figures")
MIN_SIDE = 100                      # taille minimale (en points PDF) d'une figure
CAPTION_RE = re.compile(r"^(Figure|Fig\.)\s*\d+", re.I)

def overlap_area(a, b):
    i = a & b
    return 0 if i.is_empty else i.width * i.height

def table_regions(page):
    try:
        return [pymupdf.Rect(t.bbox) for t in page.find_tables().tables]
    except Exception:
        return []

def is_boxy(drawings, rect):
    """Vrai si la zone ne contient que des traits horizontaux/verticaux et des
    rectangles (tableau, encadré). Un schéma a des courbes ou des traits obliques."""
    zone = rect + (-2, -2, 2, 2)
    for d in drawings:
        if pymupdf.Rect(d["rect"]) not in zone:
            continue
        for item in d["items"]:
            if item[0] == "c":                       # courbe de Bézier
                return False
            if item[0] == "l":
                p1, p2 = item[1], item[2]
                if abs(p1.x - p2.x) > 1 and abs(p1.y - p2.y) > 1:
                    return False                     # trait oblique (flèche)
    return True

def figure_regions(page):
    """Renvoie [(rect, source)] : images intégrées + schémas vectoriels,
    hors tableaux, encadrés et doublons."""
    cands = [(pymupdf.Rect(info["bbox"]), "image") for info in page.get_image_info()]
    try:
        drawings = page.get_drawings()
        for r in page.cluster_drawings():
            r = pymupdf.Rect(r)
            if not is_boxy(drawings, r):
                cands.append((r, "vectoriel"))
    except Exception:
        pass
    cands = [(r, s) for r, s in cands if r.width >= MIN_SIDE and r.height >= MIN_SIDE]

    tables = table_regions(page)
    cands = [(r, s) for r, s in cands
             if not any(overlap_area(t, r) > 0.5 * r.width * r.height for t in tables)]

    cands.sort(key=lambda c: c[0].width * c[0].height, reverse=True)
    kept = []
    for r, s in cands:
        if not any(overlap_area(k, r) > 0.6 * r.width * r.height for k, _ in kept):
            kept.append((r, s))
    return sorted(kept, key=lambda c: (c[0].y0, c[0].x0))

def find_caption(page, rect):
    best, best_d = "", 120           # la légende doit être proche de la figure
    for b in page.get_text("blocks"):
        text = " ".join(b[4].split())
        if CAPTION_RE.match(text):
            d = abs(b[1] - rect.y1)
            if d < best_d:
                best, best_d = text, d
    return best[:300]

def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for f in FIG_DIR.glob("*.png"):
        f.unlink()

    model = SentenceTransformer("clip-ViT-B-32", device="cuda")
    client = QdrantClient(path="./qdrant_data")
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            COLLECTION, vectors_config=VectorParams(size=512, distance=Distance.COSINE))

    keep_ids = set()
    for pdf_path in sorted(DOCS_DIR.glob("*.pdf")):
        doc_id, groups = pdf_path.stem, list(groups_for(pdf_path.name))
        records = []
        with pymupdf.open(pdf_path) as pdf:
            for pno, page in enumerate(pdf, start=1):
                for i, (rect, source) in enumerate(figure_regions(page)):
                    clip = (rect + (-4, -4, 4, 4)) & page.rect
                    element_id = f"{doc_id}_p{pno}_fig{i}"
                    out = FIG_DIR / f"{element_id}.png"
                    page.get_pixmap(clip=clip, dpi=150).save(out)
                    records.append({
                        "document_id": doc_id, "page": pno, "element_id": element_id,
                        "caption": find_caption(page, rect), "image_path": str(out),
                        "source": source, "allowed_groups": groups,
                    })
                    print(f"  p.{pno} fig{i} [{source}]")
        if not records:
            print(f"{pdf_path.name} : aucune figure détectée")
            continue
        images = [Image.open(r["image_path"]).convert("RGB") for r in records]
        vecs = model.encode(images, batch_size=16, normalize_embeddings=True)
        points = [PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, r["element_id"])),
                              vector=v.tolist(), payload=r)
                  for r, v in zip(records, vecs)]
        client.upsert(COLLECTION, points=points)
        keep_ids.update(p.id for p in points)
        print(f"{pdf_path.name} : {len(records)} figures indexées")

    # supprime tout point qui n'a pas été réindexé dans cette exécution (fantômes)
    stale, offset = [], None
    while True:
        pts, offset = client.scroll(COLLECTION, limit=256, offset=offset, with_payload=False)
        stale += [p.id for p in pts if str(p.id) not in keep_ids]
        if offset is None:
            break
    if stale:
        client.delete(COLLECTION, points_selector=PointIdsList(points=stale))
    print(f"{len(stale)} points obsolètes supprimés ; total dans l'index : "
          f"{client.count(COLLECTION).count}")

if __name__ == "__main__":
    main()