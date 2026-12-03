"""Évaluation reproductible de MAINTiDOC.

Recherche (Recall@5, nDCG@5, MRR@10) pour une ou plusieurs configurations de reranker,
fuites entre groupes, et en option évaluation de bout en bout (statut, citations, latence).

    python evaluate.py                                   # sans reranker
    python evaluate.py --rerankers none,base,models/reranker-adapte-v1
    python evaluate.py --dataset-test data/rerank/test.jsonl --rerankers none,base,models/reranker-adapte-v1
    python evaluate.py --e2e                             # + génération des réponses (lent)

À lancer API arrêtée si Qdrant est en mode local (dossier ./qdrant_data).
"""
import argparse, json, math, statistics, time, unicodedata
from datetime import datetime
from pathlib import Path

def nfc(s):
    # les noms de fichiers Windows/macOS peuvent être en NFD (é = e + accent)
    return unicodedata.normalize("NFC", s or "")

def matches(hit, item):
    if item.get("element_id"):
        return nfc(hit["element_id"]) == nfc(item["element_id"])
    return nfc(hit["document_id"]) == nfc(item["document_id"]) and hit["page"] == item["page"]

def relevance(ranking, expected):
    """Liste 0/1 par rang ; chaque élément attendu n'est compté qu'une fois."""
    found, rels = set(), []
    for hit in ranking:
        rel = 0
        for j, item in enumerate(expected):
            if j not in found and matches(hit, item):
                found.add(j)
                rel = 1
                break
        rels.append(rel)
    return rels

def recall_at(rels, n_expected, k=5):
    return sum(rels[:k]) / n_expected if n_expected else 0.0

def ndcg_at(rels, n_expected, k=5):
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rels[:k]))
    idcg = sum(1 / math.log2(i + 2) for i in range(min(n_expected, k)))
    return dcg / idcg if idcg else 0.0

def mrr_at(rels, k=10):
    for i, r in enumerate(rels[:k]):
        if r:
            return 1.0 / (i + 1)
    return 0.0

def p95(values):
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, math.ceil(0.95 * len(values)) - 1)]

def load_questions(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            rows.append(json.loads(line))
    return rows

def load_dataset_test(path):
    """Questions du split de test du jeu d'adaptation : le passage positif est attendu."""
    rows = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        ex = json.loads(line)
        rows.append({"id": f"ds{i:04d}", "category": "jeu_adaptation",
                     "groups": ["technicien", "responsable"], "question": ex["question"],
                     "expected": [{"element_id": ex["positive_id"]}]})
    return rows

def leaked(items, forbidden):
    forbidden = {nfc(d) for d in forbidden}
    return [i for i in items if nfc(i["document_id"]) in forbidden]

def evaluate_retrieval(rag, questions):
    per_q, scores = [], {"recall@5": [], "ndcg@5": [], "mrr@10": []}
    leaks = 0
    for q in questions:
        ranking = rag.rank(q["question"], q["groups"])
        n_leak = len(leaked(ranking, q.get("forbidden", [])))
        leaks += n_leak
        row = {"id": q["id"], "category": q["category"], "leaks": n_leak,
               "top5": [f"{h['document_id']} p.{h['page']} ({h['kind']})" for h in ranking[:5]]}
        if q["expected"]:
            rels = relevance(ranking[:10], q["expected"])
            n = len(q["expected"])
            row.update({"recall@5": recall_at(rels, n), "ndcg@5": ndcg_at(rels, n),
                        "mrr@10": mrr_at(rels)})
            for key in scores:
                scores[key].append(row[key])
        per_q.append(row)
    summary = {k: round(statistics.mean(v), 4) if v else None for k, v in scores.items()}
    summary.update({"questions_notees": len(scores["mrr@10"]), "fuites": leaks})
    return summary, per_q

def evaluate_e2e(rag, questions):
    per_q, latencies = [], []
    ok_status, cited, cited_ok, leaks = 0, 0, 0, 0
    for q in questions:
        t0 = time.time()
        if q.get("photo"):
            result = rag.ask_with_photo(q["question"], Path(q["photo"]).read_bytes(), q["groups"])
        else:
            result = rag.ask(q["question"], q["groups"])
        latency = time.time() - t0
        latencies.append(latency)

        expected_status = q.get("expected_status") or (
            "answered" if q["expected"] else "no_source|needs_clarification")
        good = result.status in expected_status.split("|")
        ok_status += good
        cits = [c.model_dump() for c in result.citations]
        good_cits = [c for c in cits if any(matches(c, e) for e in q["expected"])]
        cited += len(cits)
        cited_ok += len(good_cits)
        shown = cits + [f.model_dump() for f in result.figures]
        n_leak = len(leaked(shown, q.get("forbidden", [])))
        leaks += n_leak
        per_q.append({"id": q["id"], "category": q["category"], "status": result.status,
                      "status_ok": good, "citations": len(cits),
                      "citations_attendues": len(good_cits), "leaks": n_leak,
                      "latence_s": round(latency, 2)})
    summary = {
        "statut_correct": round(ok_status / len(questions), 4) if questions else None,
        "citations_sur_pages_attendues": round(cited_ok / cited, 4) if cited else None,
        "fuites": leaks,
        "latence_mediane_s": round(statistics.median(latencies), 2) if latencies else None,
        "latence_p95_s": round(p95(latencies), 2) if latencies else None,
    }
    return summary, per_q

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", default="eval/questions.jsonl")
    ap.add_argument("--dataset-test", help="split de test du jeu d'adaptation (JSONL)")
    ap.add_argument("--rerankers", default="none",
                    help="liste séparée par des virgules : none, base, nom HF ou dossier")
    ap.add_argument("--e2e", action="store_true", help="génère aussi les réponses (lent)")
    ap.add_argument("--out", default="eval/results")
    args = ap.parse_args()

    import rag, rerank                       # charge les modèles (GPU)
    questions = (load_dataset_test(args.dataset_test) if args.dataset_test
                 else load_questions(args.questions))
    report = {"date": datetime.now().isoformat(timespec="seconds"),
              "source": args.dataset_test or args.questions, "llm": rag.LLM,
              "prompt_version": rag.PROMPT_VERSION, "configurations": {}}

    for name in [n.strip() for n in args.rerankers.split(",") if n.strip()]:
        model = None if name == "none" else (rerank.BASE_RERANKER if name == "base" else name)
        rag.set_reranker(model)
        label = model or "sans reranker"
        print(f"\n=== {label} ({len(questions)} questions)")
        summary, details = evaluate_retrieval(rag, questions)
        config = {"recherche": summary, "details_recherche": details}
        print("recherche :", summary)
        if args.e2e:
            summary_e2e, details_e2e = evaluate_e2e(rag, questions)
            config.update({"bout_en_bout": summary_e2e, "details_bout_en_bout": details_e2e})
            print("bout en bout :", summary_e2e)
        report["configurations"][label] = config

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"eval_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n{'configuration':45} {'Recall@5':>9} {'nDCG@5':>8} {'MRR@10':>8} {'fuites':>7}")
    for label, config in report["configurations"].items():
        s = config["recherche"]
        fmt = lambda v: f"{v:.3f}" if v is not None else "-"
        print(f"{label[:45]:45} {fmt(s['recall@5']):>9} {fmt(s['ndcg@5']):>8} "
              f"{fmt(s['mrr@10']):>8} {s['fuites']:>7}")
    print(f"\nRésultats détaillés : {path}")

if __name__ == "__main__":
    main()
