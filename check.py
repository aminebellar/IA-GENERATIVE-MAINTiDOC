import torch, pymupdf
from sentence_transformers import SentenceTransformer
from ingest import qdrant_client

print("CUDA :", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("PyMuPDF :", pymupdf.__doc__.split("\n")[0])
print("Qdrant :", qdrant_client().get_collections())
SentenceTransformer("BAAI/bge-m3")
print("BGE-M3 OK")
