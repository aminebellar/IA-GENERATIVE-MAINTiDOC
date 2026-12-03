"""Adaptation du petit reranker multilingue sur le jeu vérifié (data/rerank/*.jsonl).

    python train_reranker.py                              # -> models/reranker-adapte-v1
    python train_reranker.py --out models/reranker-adapte-v2 --epochs 2

Puis comparer les trois configurations sur le split de test :
    python evaluate.py --dataset-test data/rerank/test.jsonl --rerankers none,base,models/reranker-adapte-v1
Et sur les questions annotées à la main :
    python evaluate.py --rerankers none,base,models/reranker-adapte-v1
"""
import argparse, hashlib, json, sys
from datetime import datetime
from pathlib import Path
from build_rerank_dataset import OUT_DIR, read_jsonl
from rerank import BASE_RERANKER

def to_pairs(rows):
    """Chaque exemple donne deux paires : (question, positif, 1) et (question, négatif, 0)."""
    from datasets import Dataset
    q, p, y = [], [], []
    for r in rows:
        q += [r["question"], r["question"]]
        p += [r["positive"], r["negative"]]
        y += [1.0, 0.0]
    return Dataset.from_dict({"query": q, "passage": p, "label": y})

def pairwise_accuracy(model, rows):
    """Part des exemples où le positif est mieux noté que le négatif."""
    if not rows:
        return None
    scores = model.predict([(r["question"], t) for r in rows
                            for t in (r["positive"], r["negative"])], batch_size=32)
    return round(sum(scores[2*i] > scores[2*i + 1] for i in range(len(rows))) / len(rows), 4)

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=BASE_RERANKER)
    ap.add_argument("--out", default="models/reranker-adapte-v1")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--force", action="store_true", help="écraser une version existante")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists() and not args.force:
        sys.exit(f"{out} existe déjà : choisir un nouveau numéro de version ou --force.")
    train, val = read_jsonl(OUT_DIR / "train.jsonl"), read_jsonl(OUT_DIR / "val.jsonl")
    if not train:
        sys.exit("Pas de données : lancer build_rerank_dataset.py generate, "
                 "review_dataset.py puis build_rerank_dataset.py split.")
    print(f"train : {len(train)} exemples · val : {len(val)} exemples")

    from sentence_transformers.cross_encoder import (
        CrossEncoder, CrossEncoderTrainer, CrossEncoderTrainingArguments)
    from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss

    model = CrossEncoder(args.base, num_labels=1, device="cuda", max_length=512)
    acc_before = pairwise_accuracy(model, val)
    print(f"précision par paires (val) avant adaptation : {acc_before}")

    training_args = CrossEncoderTrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        fp16=True,
        eval_strategy="epoch" if val else "no",
        save_strategy="epoch" if val else "no",
        load_best_model_at_end=bool(val),
        metric_for_best_model="eval_loss",
        save_total_limit=1,
        logging_steps=20,
        seed=42,
        report_to="none",
    )
    trainer = CrossEncoderTrainer(
        model=model, args=training_args, train_dataset=to_pairs(train),
        eval_dataset=to_pairs(val) if val else None, loss=BinaryCrossEntropyLoss(model))
    trainer.train()
    model.save_pretrained(str(out))

    acc_after = pairwise_accuracy(model, val)
    print(f"précision par paires (val) après adaptation : {acc_after}")
    meta = {
        "version": out.name, "date": datetime.now().isoformat(timespec="seconds"),
        "base": args.base, "epochs": args.epochs, "batch": args.batch, "lr": args.lr,
        "train_examples": len(train), "val_examples": len(val),
        "train_sha256": sha256(OUT_DIR / "train.jsonl"),
        "split": json.loads((OUT_DIR / "split.json").read_text(encoding="utf-8"))
                 if (OUT_DIR / "split.json").exists() else None,
        "val_pairwise_accuracy": {"avant": acc_before, "apres": acc_after},
    }
    (out / "maintidoc_reranker.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Reranker enregistré dans {out}. Pour l'utiliser : RERANKER={out} dans .env")

if __name__ == "__main__":
    main()
