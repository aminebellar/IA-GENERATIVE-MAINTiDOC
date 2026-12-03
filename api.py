import os, re, time, logging, secrets, threading
import ollama
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Depends, File, Form, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from rag import ask, ask_with_photo, index_pdf, index_pdf_figures, get_figure
from vision import MAX_IMAGE_BYTES
from ingest import groups_for, save_groups, groups_file
from figures import FIG_DIR

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("maintidoc")
DEBUG = os.getenv("DEBUG") == "1"

# Identités de démonstration : jeton -> (nom, groupes). Les jetons viennent de .env.
USERS = []
for env_name, name, groups in (
    ("TOKEN_TECHNICIEN", "technicien_demo", ["technicien"]),
    ("TOKEN_RESPONSABLE", "responsable_demo", ["responsable"]),
):
    token = os.getenv(env_name, "")
    if token:                                   # un jeton vide n'ouvre aucun accès
        USERS.append({"token": token, "name": name, "groups": groups})

app = FastAPI(title="MAINTiDOC API", version="0.2")
_lock = threading.Lock()                        # une requête à la fois (GPU limité)
DOCS_DIR = Path("data/docs")
MAX_UPLOAD_SIZE = 25 * 1024 * 1024

def current_user(authorization: str = Header(default="")):
    token = authorization.removeprefix("Bearer ").strip()
    for user in USERS:
        if secrets.compare_digest(token, user["token"]):
            return user
    raise HTTPException(status_code=401, detail="Jeton invalide ou absent")

class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask")
def ask_endpoint(req: AskRequest, user=Depends(current_user)):
    t0 = time.time()
    with _lock:
        result = ask(req.question, user["groups"])
    return public(result, user, "ask", t0)

def public(result, user, route, t0):
    data = result.model_dump(exclude_none=True)
    if not DEBUG:                               # traces internes réservées au debug
        for key in ("raw_llm", "raw_vlm", "support_trace"):
            data.pop(key, None)
    # journalisation minimale : métadonnées uniquement, jamais le contenu
    log.info("user=%s route=%s status=%s citations=%d figures=%d latency=%.1fs",
             user["name"], route, result.status, len(result.citations),
             len(result.figures), time.time() - t0)
    return data

@app.post("/analyze")
def analyze_endpoint(file: UploadFile = File(...),
                     question: str = Form(default="", max_length=500),
                     user=Depends(current_user)):
    """Photo d'équipement (+ question facultative) -> réponse sourcée ou clarification."""
    t0 = time.time()
    content = file.file.read(MAX_IMAGE_BYTES + 1)
    try:
        with _lock:
            result = ask_with_photo(question.strip(), content, user["groups"])
    except ValueError as error:                 # image vide, trop grosse ou illisible
        raise HTTPException(status_code=422, detail=str(error)) from error
    except ollama.ResponseError as error:
        log.error("VLM indisponible : %s", error)
        raise HTTPException(
            status_code=503,
            detail="Le modèle de vision est indisponible (lancer : ollama pull qwen2.5vl:3b).",
        ) from error
    return public(result, user, "analyze", t0)

@app.post("/documents", status_code=201)
def upload_document(file: UploadFile = File(...), user=Depends(current_user)):
    original_name = file.filename or ""
    filename = Path(original_name.replace("\\", "/")).name
    filename = re.sub(r'[<>:"|?*\x00-\x1f]', "_", filename).strip(" .")
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Seuls les fichiers PDF sont acceptés.")
    # extension normalisée : « Doc.PDF » et « Doc.pdf » donnent le même document_id
    stem = filename[:-4].strip(" .")
    if not stem:
        raise HTTPException(status_code=400, detail="Nom de fichier invalide.")
    filename = f"{stem[:176].rstrip(' .')}.pdf"

    allowed_groups = [
        group for group in user["groups"] if group in groups_for(filename)
    ]
    if not allowed_groups:
        raise HTTPException(
            status_code=403,
            detail="Ce profil n’est pas autorisé à indexer ce document.",
        )

    content = file.file.read(MAX_UPLOAD_SIZE + 1)
    if not content:
        raise HTTPException(status_code=400, detail="Le fichier PDF est vide.")
    if len(content) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Le fichier dépasse la taille maximale de 25 Mo.",
        )

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = DOCS_DIR / filename
    with _lock:
        if pdf_path.exists():
            raise HTTPException(
                status_code=409,
                detail="Un document portant ce nom existe déjà.",
            )
        try:
            pdf_path.write_bytes(content)
            # mémorise les groupes pour que ingest.py / figures.py les conservent
            save_groups(pdf_path, allowed_groups)
            indexed_passages = index_pdf(pdf_path, allowed_groups)
        except ValueError as error:
            pdf_path.unlink(missing_ok=True)
            groups_file(pdf_path).unlink(missing_ok=True)
            raise HTTPException(status_code=422, detail=str(error)) from error
        except Exception as error:
            pdf_path.unlink(missing_ok=True)
            groups_file(pdf_path).unlink(missing_ok=True)
            log.exception("PDF indexing failed for user=%s", user["name"])
            raise HTTPException(
                status_code=500,
                detail="Une erreur est survenue pendant l’indexation du PDF.",
            ) from error

        # figures : un échec n'annule pas l'import du texte
        try:
            indexed_figures = index_pdf_figures(pdf_path, allowed_groups)
        except Exception:
            indexed_figures = 0
            log.exception("Figure indexing failed for user=%s", user["name"])

    document_id = pdf_path.stem
    log.info(
        "user=%s indexed_document=%s passages=%d figures=%d",
        user["name"],
        document_id,
        indexed_passages,
        indexed_figures,
    )
    return {"document_id": document_id, "indexed_passages": indexed_passages,
            "indexed_figures": indexed_figures}

@app.get("/figures/{element_id}")
def figure_image(element_id: str, user=Depends(current_user)):
    """Image d'une figure, seulement si le profil a accès au document."""
    with _lock:
        payload = get_figure(element_id, user["groups"])
    # 404 dans les deux cas : ne révèle pas l'existence d'une figure interdite
    if payload is None:
        raise HTTPException(status_code=404, detail="Figure introuvable.")
    path = Path(payload["image_path"]).resolve()
    if FIG_DIR.resolve() not in path.parents or not path.is_file():
        raise HTTPException(status_code=404, detail="Figure introuvable.")
    log.info("user=%s figure=%s", user["name"], element_id)
    return FileResponse(path, media_type="image/png")
