"""Task 7, part 1: print and save the reference accuracy of the Bowman/LSTM NLI model.

The predictions come from nli/code/snli_eval.py --eval, which writes one row per SNLI dev
example (gold label, predicted label) to nli/data/analysis/preds/6_snli_1.0_dev.csv.
This script recomputes the accuracy from the gold and predicted labels (it does not trust
the 'correct' column) and reports it two ways:

  * all rows:      every dev example counts, including the ones with no gold label ("UNK")
  * labeled only:  only examples that have a real gold label (entailment/neutral/contradiction)

The second number is the fair one to compare against the LLM, because the LLM is only
evaluated on examples that have a gold label.

Usage (from the task7_nli_llm folder):
    python lstm_reference_accuracy.py
    python lstm_reference_accuracy.py --preds ../nli/data/analysis/preds/6_snli_1.0_dev.csv

Outputs (next to this script): lstm_reference_accuracy.json and lstm_reference_accuracy.txt
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ["entailment", "neutral", "contradiction"]


def compute(rows):
    total = len(rows)
    gold_counts = Counter(gt for gt, _ in rows)

    all_correct = sum(1 for gt, pred in rows if gt == pred)

    labeled = [(gt, pred) for gt, pred in rows if gt in LABELS]
    lab_correct = sum(1 for gt, pred in labeled if gt == pred)

    per_class = {}
    seen = defaultdict(int)
    hit = defaultdict(int)
    for gt, pred in labeled:
        seen[gt] += 1
        hit[gt] += int(gt == pred)
    for lab in LABELS:
        per_class[lab] = {
            "n": seen[lab],
            "correct": hit[lab],
            "accuracy": hit[lab] / seen[lab] if seen[lab] else None,
        }

    pred_counts = Counter(pred for _, pred in labeled)

    return {
        "n_rows": total,
        "gold_label_counts": dict(gold_counts),
        "all_rows": {
            "correct": all_correct,
            "n": total,
            "accuracy": all_correct / total if total else None,
        },
        "labeled_only": {
            "correct": lab_correct,
            "n": len(labeled),
            "accuracy": lab_correct / len(labeled) if labeled else None,
        },
        "per_class_labeled_only": per_class,
        "predicted_label_counts_labeled_only": dict(pred_counts),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="../nli/data/analysis/preds/6_snli_1.0_dev.csv")
    args = ap.parse_args()

    with open(args.preds, newline="") as f:
        reader = csv.DictReader(f)
        rows = [(r["gt"], r["pred"]) for r in reader]

    res = compute(rows)
    res["source_file"] = args.preds
    res["model"] = "Bowman/LSTM (nli/models/bowman_snli/6.pth)"

    lines = []
    lines.append("Bowman/LSTM reference accuracy on the SNLI dev set")
    lines.append(f"Predictions file: {args.preds}")
    lines.append(f"Rows: {res['n_rows']}   gold label counts: {res['gold_label_counts']}")
    a = res["all_rows"]
    b = res["labeled_only"]
    lines.append(f"Accuracy, all rows:        {a['correct']}/{a['n']} = {a['accuracy']:.4f}")
    lines.append(f"Accuracy, labeled only:    {b['correct']}/{b['n']} = {b['accuracy']:.4f}")
    for lab, d in res["per_class_labeled_only"].items():
        lines.append(f"  {lab:<13} {d['correct']}/{d['n']} = {d['accuracy']:.4f}")
    text = "\n".join(lines)
    print(text)

    here = Path(__file__).resolve().parent
    (here / "lstm_reference_accuracy.json").write_text(json.dumps(res, indent=2))
    (here / "lstm_reference_accuracy.txt").write_text(text + "\n")
    print("\nSaved lstm_reference_accuracy.json and lstm_reference_accuracy.txt")


if __name__ == "__main__":
    main()
