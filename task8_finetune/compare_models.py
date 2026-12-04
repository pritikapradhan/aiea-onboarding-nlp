"""Task 8: compare the fine-tuned Qwen classifier with the earlier models (standard library only).

Inputs (defaults assume the repo layout compexp/task8_finetune and compexp/task7_nli_llm, nli):
  --finetuned  results/dev_predictions.csv                       fine-tuned model (gt,pred,correct)
  --lstm       ../nli/data/analysis/preds/6_snli_1.0_dev.csv     Bowman/LSTM     (gt,pred,correct)
  --llm        ../task7_nli_llm/llm_nli_predictions.jsonl        prompted Qwen on 500 sampled examples
  --log        results/full_run.log                              training log (learning curve)
  --metrics    results/metrics.json                              training time, GPU memory, ...

Outputs: prints a summary and writes comparison.md and comparison.json next to this script.
"""
import argparse
import csv
import json
import math
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

LABELS = ["entailment", "neutral", "contradiction"]


def load_csv(path):
    with open(path, newline="") as f:
        return [(r["gt"], r["pred"]) for r in csv.DictReader(f)]


def wilson(correct, n, z=1.96):
    if n == 0:
        return (None, None)
    p = correct / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def mcnemar_exact(b, c):
    """Two-sided exact p-value for b vs c discordant pairs (null: each is equally likely)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, float(Fraction(2 * tail, 2 ** n)))


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def acc_row(name, correct, n):
    lo, hi = wilson(correct, n)
    return {"name": name, "correct": correct, "n": n, "accuracy": correct / n if n else None,
            "ci95": [lo, hi]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--finetuned", default="results/dev_predictions.csv")
    ap.add_argument("--lstm", default="../nli/data/analysis/preds/6_snli_1.0_dev.csv")
    ap.add_argument("--llm", default="../task7_nli_llm/llm_nli_predictions.jsonl")
    ap.add_argument("--log", default="results/full_run.log")
    ap.add_argument("--metrics", default="results/metrics.json")
    args = ap.parse_args()

    ft = load_csv(args.finetuned)
    ls = load_csv(args.lstm)
    out = {}
    md = ["# Task 8: fine-tuned Qwen vs earlier models\n"]

    # --- alignment check -------------------------------------------------------------
    if len(ft) != len(ls):
        raise SystemExit(f"Row counts differ: fine-tuned {len(ft)} vs LSTM {len(ls)}")
    mismatches = sum(1 for (g1, _), (g2, _) in zip(ft, ls) if g1 != g2)
    out["rows"] = len(ft)
    out["gold_label_mismatches"] = mismatches
    msg = (f"Rows: {len(ft)}. Gold labels that differ between the two prediction files: "
           f"{mismatches}.")
    print(msg)
    md.append(msg + (" The files line up row by row.\n" if mismatches == 0 else
                     " WARNING: the files do not line up, so the paired comparison is invalid.\n"))

    labeled = [i for i, (g, _) in enumerate(ft) if g in LABELS]
    n = len(labeled)

    # --- full labeled dev set --------------------------------------------------------
    ft_ok = {i: ft[i][1] == ft[i][0] for i in labeled}
    ls_ok = {i: ls[i][1] == ls[i][0] for i in labeled}
    rows = [acc_row("Fine-tuned Qwen classifier", sum(ft_ok.values()), n),
            acc_row("Bowman/LSTM", sum(ls_ok.values()), n)]
    out["full_dev"] = rows
    md.append(f"## All {n} labeled dev examples\n")
    md.append("| Model | Accuracy | 95% CI |\n|---|---|---|")
    for r in rows:
        md.append(f"| {r['name']} | {pct(r['accuracy'])} ({r['correct']}/{r['n']}) | "
                  f"{pct(r['ci95'][0])} to {pct(r['ci95'][1])} |")

    both = sum(1 for i in labeled if ft_ok[i] and ls_ok[i])
    only_ft = sum(1 for i in labeled if ft_ok[i] and not ls_ok[i])
    only_ls = sum(1 for i in labeled if ls_ok[i] and not ft_ok[i])
    neither = n - both - only_ft - only_ls
    p = mcnemar_exact(only_ft, only_ls)
    out["paired"] = {"both_correct": both, "only_finetuned": only_ft, "only_lstm": only_ls,
                     "both_wrong": neither, "mcnemar_exact_p": p}
    md.append(f"\nPaired comparison: both correct {both}, only fine-tuned correct {only_ft}, "
              f"only LSTM correct {only_ls}, both wrong {neither} "
              f"(exact McNemar p = {p:.2g}).\n")

    # --- per class -----------------------------------------------------------------
    md.append("## Accuracy per true class\n")
    md.append("| Class | Fine-tuned | LSTM |\n|---|---|---|")
    per = {}
    for lab in LABELS:
        idx = [i for i in labeled if ft[i][0] == lab]
        a = sum(ft_ok[i] for i in idx) / len(idx)
        b = sum(ls_ok[i] for i in idx) / len(idx)
        per[lab] = {"n": len(idx), "finetuned": a, "lstm": b}
        md.append(f"| {lab} ({len(idx)}) | {pct(a)} | {pct(b)} |")
    out["per_class"] = per

    # --- fine-tuned model's most common mistakes ------------------------------------
    conf = Counter((ft[i][0], ft[i][1]) for i in labeled if not ft_ok[i])
    md.append("\n## Fine-tuned model's most common mistakes (true label -> predicted)\n")
    for (g, pr), c in conf.most_common(6):
        md.append(f"- {g} -> {pr}: {c}")
    out["confusions"] = {f"{g}->{pr}": c for (g, pr), c in conf.most_common()}

    # --- the 500 examples used for the prompted Qwen --------------------------------
    if Path(args.llm).exists():
        recs = [json.loads(l) for l in open(args.llm)]
        idxs = [r["index"] for r in recs]
        m = len(idxs)
        rows500 = [acc_row("Fine-tuned Qwen classifier", sum(ft_ok[i] for i in idxs), m),
                   acc_row("Bowman/LSTM", sum(ls_ok[i] for i in idxs), m)]
        for strat in recs[0]["strategies"]:
            rows500.append(acc_row(f"Qwen prompted: {strat}",
                                   sum(r["strategies"][strat]["label"] == r["gold"] for r in recs),
                                   m))
        out["subset"] = rows500
        md.append(f"\n## The {m} sampled examples used in Task 7\n")
        md.append("| Model | Accuracy | 95% CI |\n|---|---|---|")
        for r in rows500:
            md.append(f"| {r['name']} | {pct(r['accuracy'])} | "
                      f"{pct(r['ci95'][0])} to {pct(r['ci95'][1])} |")
        md.append("\nNote: the *_generate rows come from the first Task 7 run, which used Qwen's "
                  "default repetition penalty; the *_logits rows are plain greedy scoring.")
    else:
        md.append(f"\n(Skipped the Task 7 subset comparison: {args.llm} not found.)")

    # --- training details ---------------------------------------------------------------
    if Path(args.metrics).exists():
        mt = json.loads(Path(args.metrics).read_text())
        out["training"] = {k: mt.get(k) for k in
                           ["model", "mode", "lr", "batch_size", "epochs", "train_examples",
                            "steps", "train_minutes", "gpu", "mixed_precision", "peak_gpu_gb"]}
        t = out["training"]
        md.append("\n## Training setup\n")
        md.append(f"- {t['model']}, mode {t['mode']}, learning rate {t['lr']}, batch size "
                  f"{t['batch_size']}, {t['epochs']} epoch(s) over {t['train_examples']} examples "
                  f"({t['steps']} steps)")
        md.append(f"- {t['gpu']}, mixed precision {t['mixed_precision']}, "
                  f"{t['train_minutes']} minutes, peak GPU memory {t['peak_gpu_gb']} GB")
    if Path(args.log).exists():
        curve = []
        for line in open(args.log):
            m2 = re.search(r"\[eval (\w+), step (\d+)\] dev accuracy ([0-9.]+)", line)
            if m2:
                curve.append((int(m2.group(2)), float(m2.group(3))))
        if curve:
            out["learning_curve"] = curve
            md.append("\n## Learning curve (dev accuracy during training)\n")
            md.append("| Step | Dev accuracy |\n|---|---|")
            for s, a in curve:
                md.append(f"| {s} | {100 * a:.1f}% |")

    text = "\n".join(md) + "\n"
    print("\n" + text)
    here = Path(__file__).resolve().parent
    (here / "comparison.md").write_text(text)
    (here / "comparison.json").write_text(json.dumps(out, indent=2))
    print("Saved comparison.md and comparison.json")


if __name__ == "__main__":
    main()
