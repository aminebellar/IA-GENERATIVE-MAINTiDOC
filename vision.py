"""Analyse d'une photographie d'équipement avec un VLM à poids ouverts (Ollama)."""
import io, json
from pathlib import Path
from typing import Optional
import yaml, ollama
from PIL import Image
from pydantic import BaseModel, ValidationError

VLM = "qwen2.5vl:3b"            # Qwen2.5-VL-7B ne tient pas sur une RTX 3050 portable
VISION_PROMPT_VERSION = "visual_analysis_v1"
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_SIDE = 1024                  # limite les tokens image et la VRAM
MAX_ITEMS, MAX_CHARS = 8, 200    # bornes sur ce que le VLM renvoie

_system = yaml.safe_load(
    Path(f"prompts/{VISION_PROMPT_VERSION}.yaml").read_text(encoding="utf-8"))["system"]

class VisualAnalysis(BaseModel):
    identifiable: bool = False
    equipment: Optional[str] = None
    brand_model: Optional[str] = None
    visible_text: list[str] = []
    indicators: list[str] = []
    observations: list[str] = []
    uncertainties: list[str] = []
    search_query: str = ""
    clarification_question: Optional[str] = None

    def summary(self):
        """Résumé lisible, transmis au LLM et affiché au technicien."""
        lines = []
        if self.equipment:
            lines.append(f"Équipement : {self.equipment}")
        if self.brand_model:
            lines.append(f"Marque / modèle lus : {self.brand_model}")
        for label, items in (("Texte lisible", self.visible_text),
                             ("Voyants / afficheurs", self.indicators),
                             ("Observations", self.observations)):
            if items:
                lines.append(f"{label} : " + " ; ".join(items))
        return "\n".join(lines)

def prepare_image(data):
    """Vérifie que c'est une image, la réduit et retire les métadonnées (EXIF, GPS).
    Renvoie (image PIL RGB, octets JPEG)."""
    if not data:
        raise ValueError("L'image est vide.")
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("L'image dépasse la taille maximale de 10 Mo.")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError("Le fichier n'est pas une image lisible.") from error
    img = img.convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)      # ré-encodage : aucune métadonnée conservée
    return img, buf.getvalue()

def _clip(value):
    if isinstance(value, str):
        return value.strip()[:MAX_CHARS]
    if isinstance(value, list):
        return [str(v).strip()[:MAX_CHARS] for v in value if str(v).strip()][:MAX_ITEMS]
    return value

def parse_analysis(raw):
    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError
        data = {k: _clip(v) for k, v in data.items() if k in VisualAnalysis.model_fields}
        for key in ("equipment", "brand_model", "clarification_question"):
            if data.get(key) in ("", "null", "None"):
                data[key] = None
        return VisualAnalysis.model_validate(data)
    except (ValueError, ValidationError):
        return VisualAnalysis(
            identifiable=False,
            uncertainties=["L'analyse de l'image n'a pas produit de résultat exploitable."])

def analyze_photo(jpeg_bytes, question=""):
    """Un appel au VLM ; renvoie (VisualAnalysis, réponse brute)."""
    user = "Analyse cette photo d'équipement."
    if question:
        user += f"\nQUESTION du technicien (contexte uniquement) : {question}"
    resp = ollama.chat(
        model=VLM,
        messages=[{"role": "system", "content": _system},
                  {"role": "user", "content": user, "images": [jpeg_bytes]}],
        format="json",
        options={"temperature": 0, "num_ctx": 4096, "num_predict": 512},
    )
    raw = resp["message"]["content"].strip()
    return parse_analysis(raw), raw
