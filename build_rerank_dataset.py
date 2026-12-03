"""Jeu d'adaptation du reranker : (question, passage pertinent, passage négatif difficile).

    python build_rerank_dataset.py generate --max 1500   # génère (reprend là où il s'est arrêté)
    python review_dataset.py                             # vérification humaine, obligatoire
    python build_rerank_dataset.py split                 # train / val / test séparés par document

Les questions sont générées par le LLM local à partir des passages indexés ; le négatif
difficile est le passage le mieux classé par BGE-M3 qui ne vient pas de la même page.
Seuls les exemples vérifiés (verified = true) entrent dans les splits.
À lancer API arrêtée si Qdrant est en mode local.
"""
import argparse, json, random, sys
from collections import Counter
from pathlib import Path

OUT_DIR = Path("data/rerank")
GENERATED = OUT_DIR / "generated.jsonl"
PROMPT_VERSION = "dataset_question_v1"
MIN_CHARS = 200
SEED = 42

def read_jsonl(path):
    if not Path(path).exists():
        return []
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]

def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                          encoding="utf-8")

def all_passages(client, collection):
    points, offset = [], None
    while True:
        batch, offset = client.scroll(collection, limit=256, offset=offset, with_payload=True)
        points += [p.payload for p in batch]
        if offset is None:
            return points

def generate(args):
    import yaml, ollama
    from sentence_transformers import SentenceTransformer
    from ingest import qdrant_client, COLLECTION

    system = yaml.safe_load(Path(f"prompts/{PROMPT_VERSION}.yaml")
                            .read_text(encoding="utf-8"))["system"]
    embedder = SentenceTransformer("BAAI/bge-m3", device="cuda").half()
    client = qdrant_client()

    passages = [p for p in all_passages(client, COLLECTION) if len(p["text"]) >= MIN_CHARS]
    random.Random(SEED).shuffle(passages)
    existing = read_jsonl(GENERATED)
    done = {r["positive_id"] for r in existing} | {r["positive_id"] for r in
                                                   read_jsonl(OUT_DIR / "skipped.jsonl")}
    todo = [p for p in passages if p["element_id"] not in done]
    remaining = max(0, args.max - len(existing))
    print(f"{len(passages)} passages exploitables, {len(existing)} exemples déjà générés, "
          f"{min(remaining, len(todo))} à générer.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    made = 0
    with open(GENERATED, "a", encoding="utf-8") as out, \
         open(OUT_DIR / "skipped.jsonl", "a", encoding="utf-8") as skipped:
        for p in todo:
            if made >= remaining:
                break
            resp = ollama.chat(
                model=args.llm, format="json",
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": f"PASSAGE :\n{p['text']}"}],
                options={"temperature": 0.3, "num_ctx": 2048, "num_predict": 80})
            try:
                question = json.loads(resp["message"]["content"]).get("question")
            except (ValueError, AttributeError):
                question = None
            if not isinstance(question, str) or len(question.strip()) < 10:
                skipped.write(json.dumps({"positive_id": p["element_id"]}) + "\n")
                continue
            question = question.strip()

            vec = embedder.encode(question, normalize_embeddings=True).tolist()
            hits = client.query_points(COLLECTION, query=vec, limit=10,
                                       with_payload=True).points
            ids = [h.payload["element_id"] for h in hits]
            negative = next((h.payload for h in hits
                             if (h.payload["document_id"], h.payload["page"])
                             != (p["document_id"], p["page"])), None)
            if negative is None:
                skipped.write(json.dumps({"positive_id": p["element_id"]}) + "\n")
                continue
            out.write(json.dumps({
                "question": question,
                "document_id": p["document_id"],
                "positive_id": p["element_id"], "positive": p["text"],
                "negative_id": negative["element_id"], "negative": negative["text"],
                "positive_rank": ids.index(p["element_id"]) + 1 if p["element_id"] in ids else None,
                "generator": f"{args.llm} / {PROMPT_VERSION}",
                "verified": None,
            }, ensure_ascii=False) + "\n")
            out.flush()
            made += 1
            if made % 25 == 0:
                print(f"  {made} exemples générés")
    print(f"Terminé : {made} nouveaux exemples dans {GENERATED}")

def split(args):
    rows = [r for r in read_jsonl(GENERATED) if r.get("verified") is True]
    if not rows:
        sys.exit("Aucun exemple vérifié : lancer d'abord python review_dataset.py")
    docs = sorted({r["document_id"] for r in rows})
    if len(docs) < 3:
        sys.exit(f"Seulement {len(docs)} document(s) : il en faut au moins 3 pour séparer "
                 "train / val / test par document.")
    random.Random(SEED).shuffle(docs)
    n_test = max(1, round(len(docs) * args.test))
    n_val = max(1, round(len(docs) * args.val))
    assignment = {d: "test" for d in docs[:n_test]}
    assignment.update({d: "val" for d in docs[n_test:n_test + n_val]})
    assignment.update({d: "train" for d in docs[n_test + n_val:]})
    for name in ("train", "val", "test"):
        part = [r for r in rows if assignment[r["document_id"]] == name]
        write_jsonl(OUT_DIR / f"{name}.jsonl", part)
        print(f"{name:5} : {len(part):5} exemples, "
              f"{sum(1 for d in docs if assignment[d] == name)} documents")
    (OUT_DIR / "split.json").write_text(json.dumps(
        {"seed": SEED, "documents": assignment,
         "exemples": dict(Counter(assignment[r["document_id"]] for r in rows))},
        ensure_ascii=False, indent=2), encoding="utf-8")

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--max", type=int, default=1500, help="nombre total d'exemples visé")
    g.add_argument("--llm", default="qwen2.5:7b")
    s = sub.add_parser("split")
    s.add_argument("--val", type=float, default=0.15)
    s.add_argument("--test", type=float, default=0.15)
    args = ap.parse_args()
    generate(args) if args.cmd == "generate" else split(args)

if __name__ == "__main__":
    main()
