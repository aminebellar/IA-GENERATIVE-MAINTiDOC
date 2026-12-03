import os, re, uuid
from pathlib import Path
import pymupdf
from PIL import Image
from sentence_transformers import SentenceTransformer
from qdrant_client.models import Distance, VectorParams, PointStruct, PointIdsList
from ingest import DOCS_DIR, load_groups, qdrant_client

COLLECTION = "maintidoc_images"
FIG_DIR = Path("data/figures")
MIN_SIDE = 100                      # taille minimale (en points PDF) d'une figure
CAPTION_RE = re.compile(r"^(Figure|Fig\.)\s*\d+", re.I)
IMAGE_MODEL = "clip-ViT-B-32"                                     # encodeur d'images
TEXT_MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"  # questions (même espace)

_image_model = None
_ocr_ready = None

def image_model():
    """Chargé à la première utilisation seulement (VRAM limitée)."""
    global _image_model
    if _image_model is None:
        _image_model = SentenceTransformer(IMAGE_MODEL, device="cuda")
    return _image_model

def ocr(image):
    """Texte lu sur la figure (Tesseract). Renvoie "" si Tesseract n'est pas installé."""
    global _ocr_ready
    if _ocr_ready is False:
        return ""
    try:
        import pytesseract
        if os.getenv("TESSERACT_CMD"):
            pytesseract.pytesseract.tesseract_cmd = os.getenv("TESSERACT_CMD")
        if _ocr_ready is None:
            pytesseract.get_tesseract_version()
            _ocr_ready = True
        try:
            text = pytesseract.image_to_string(image, lang="fra+eng")
        except pytesseract.TesseractError:          # pack de langue fra absent
            text = pytesseract.image_to_string(image)
    except Exception:
        _ocr_ready = False
        print("OCR désactivé : Tesseract introuvable (voir README).")
        return ""
    return " ".join(text.split())[:1000]

def figure_text(caption, ocr_text):
    """Texte cherchable et citable d'une figure : légende + texte lu dessus."""
    parts = []
    if caption:
        parts.append(f"Légende : {caption}")
    if ocr_text:
        parts.append(f"Texte de la figure : {ocr_text}")
    return " ; ".join(parts)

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

def ensure_collection(client):
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            COLLECTION, vectors_config=VectorParams(size=512, distance=Distance.COSINE))

def index_figures(pdf_path, groups, client, verbose=False):
    """Extrait les figures d'un PDF, les enregistre en PNG et les indexe (CLIP).
    Renvoie la liste des identifiants de points indexés."""
    pdf_path = Path(pdf_path)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    doc_id, records = pdf_path.stem, []
    with pymupdf.open(pdf_path) as pdf:
        for pno, page in enumerate(pdf, start=1):
            for i, (rect, source) in enumerate(figure_regions(page)):
                clip = (rect + (-4, -4, 4, 4)) & page.rect
                element_id = f"{doc_id}_p{pno}_fig{i}"
                out = FIG_DIR / f"{element_id}.png"
                page.get_pixmap(clip=clip, dpi=150).save(out)
                caption = find_caption(page, rect)
                ocr_text = ocr(Image.open(out))
                records.append({
                    "kind": "figure",
                    "document_id": doc_id, "page": pno, "element_id": element_id,
                    "caption": caption, "ocr_text": ocr_text,
                    "text": figure_text(caption, ocr_text),
                    "image_path": str(out), "source": source,
                    "allowed_groups": list(groups),
                })
                if verbose:
                    print(f"  p.{pno} fig{i} [{source}]{' +OCR' if ocr_text else ''}")
    if not records:
        return []
    ensure_collection(client)
    images = [Image.open(r["image_path"]).convert("RGB") for r in records]
    vecs = image_model().encode(images, batch_size=16, normalize_embeddings=True)
    points = [PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, r["element_id"])),
                          vector=v.tolist(), payload=r)
              for r, v in zip(records, vecs)]
    client.upsert(COLLECTION, points=points)
    return [p.id for p in points]

def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for f in FIG_DIR.glob("*.png"):
        f.unlink()

    client = qdrant_client()
    ensure_collection(client)

    keep_ids = set()
    for pdf_path in sorted(DOCS_DIR.glob("*.pdf")):
        ids = index_figures(pdf_path, load_groups(pdf_path), client, verbose=True)
        keep_ids.update(ids)
        print(f"{pdf_path.name} : "
              + (f"{len(ids)} figures indexées" if ids else "aucune figure détectée"))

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
