"""Vérification humaine du jeu d'adaptation (data/rerank/generated.jsonl).

Pour chaque exemple : la question est-elle bien répondue par le passage POSITIF,
et PAS par le passage NÉGATIF ?
    o = valide    n = rejeter    e = corriger la question    s = passer    q = quitter
Chaque décision est enregistrée immédiatement ; relancer reprend où on s'est arrêté.
"""
import json, sys
from build_rerank_dataset import GENERATED, read_jsonl, write_jsonl

def short(text, n=450):
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n] + " …"

def main():
    rows = read_jsonl(GENERATED)
    if not rows:
        sys.exit(f"Rien à vérifier : {GENERATED} est vide.")
    todo = [i for i, r in enumerate(rows) if r.get("verified") is None]
    print(__doc__)
    for count, i in enumerate(todo, start=1):
        r = rows[i]
        print("=" * 80)
        print(f"[{count}/{len(todo)}]  QUESTION : {r['question']}")
        print(f"\n  POSITIF ({r['positive_id']}) :\n  {short(r['positive'])}")
        print(f"\n  NÉGATIF ({r['negative_id']}) :\n  {short(r['negative'])}")
        while True:
            choice = input("\n  [o/n/e/s/q] > ").strip().lower()
            if choice in ("o", "n", "e", "s", "q"):
                break
        if choice == "q":
            break
        if choice == "s":
            continue
        if choice == "e":
            new = input("  Nouvelle question : ").strip()
            if not new:
                continue
            r["question"], r["edited"] = new, True
            choice = "o"
        r["verified"] = choice == "o"
        write_jsonl(GENERATED, rows)
    done = sum(1 for r in rows if r.get("verified") is True)
    rejected = sum(1 for r in rows if r.get("verified") is False)
    print(f"\nValidés : {done} · rejetés : {rejected} · restants : "
          f"{sum(1 for r in rows if r.get('verified') is None)}")

if __name__ == "__main__":
    main()
