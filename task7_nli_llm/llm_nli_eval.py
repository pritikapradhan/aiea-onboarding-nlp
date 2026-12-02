"""Task 7, part 2: evaluate an open LLM (Qwen) on SNLI with several prompting strategies.

Data: the SNLI dev set that the LSTM was evaluated on. The sentences are rebuilt from
nli/data/analysis/snli_1.0_dev.feats (two lines per example: premise, then hypothesis; each word
is stored as word|lemma|tag|...). The gold labels and the LSTM predictions come from
nli/data/analysis/preds/6_snli_1.0_dev.csv, whose row i belongs to example i of the .feats file.
Because the rows line up, the LSTM can be scored on exactly the same examples as the LLM.

Strategies (all use the same chat prompt; the few-shot ones add 6 hand-written examples):
  zero_shot_generate   the model writes its answer, which we parse for a label
  few_shot_generate    same, with 6 worked examples in the chat history
  zero_shot_logits     no text is generated: we compare the model's scores for the first token of
                       "entailment" / "neutral" / "contradiction" and take the highest
  few_shot_logits      same, with the 6 examples

Usage (from the task7_nli_llm folder):
    python llm_nli_eval.py --n 20                  # quick test
    python llm_nli_eval.py                         # default: 500 random examples
    python llm_nli_eval.py --n 0                   # the whole labeled dev set (many hours on CPU)
    python llm_nli_eval.py --strategies few_shot_logits

Outputs (next to this script):
    llm_nli_predictions.jsonl   one line per example, with every strategy's raw output and label
    llm_nli_results.json        accuracy and diagnostics per strategy
    llm_nli_results.md          a readable summary table
"""
import argparse
import csv
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

LABELS = ["entailment", "neutral", "contradiction"]
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

SYSTEM = (
    "You are an expert at natural language inference. You are given a premise and a hypothesis. "
    "Decide how the hypothesis relates to the premise:\n"
    "- entailment: the hypothesis must be true if the premise is true.\n"
    "- contradiction: the hypothesis must be false if the premise is true.\n"
    "- neutral: the hypothesis might be true or false; the premise does not settle it.\n"
    "Reply with exactly one lowercase word: entailment, neutral, or contradiction."
)

# Hand-written examples (not taken from SNLI dev), balanced and in mixed order.
FEW_SHOT_EXAMPLES = [
    ("A man in a blue shirt is playing a guitar on a stage.",
     "A man is playing an instrument.", "entailment"),
    ("Two children are running through a sprinkler in a yard.",
     "The children are sitting inside the house.", "contradiction"),
    ("A woman is reading a book on a park bench.",
     "The woman is waiting for her friend.", "neutral"),
    ("Three dogs are swimming in a lake.",
     "There are animals in the water.", "entailment"),
    ("A girl in a red dress is dancing alone.",
     "A boy is dancing with his sister.", "contradiction"),
    ("A man is cooking food in a kitchen.",
     "The man is cooking dinner for his family.", "neutral"),
]

STRATEGIES = {
    "zero_shot_generate": dict(few_shot=False, mode="generate"),
    "few_shot_generate": dict(few_shot=True, mode="generate"),
    "zero_shot_logits": dict(few_shot=False, mode="logits"),
    "few_shot_logits": dict(few_shot=True, mode="logits"),
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def detokenize(words):
    """Turn a list of tokens back into a readable sentence."""
    s = " ".join(words)
    s = re.sub(r"\s+([.,!?;:%)\]])", r"\1", s)
    s = re.sub(r"([(\[$])\s+", r"\1", s)
    s = re.sub(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", s)
    return s.strip()


def line_to_sentence(line):
    words = []
    for tok in line.strip().split(" "):
        if not tok:
            continue
        w = tok.split("|")[0]
        words.append(w if w else "|")
    return detokenize(words)


def load_pairs(feats_path):
    with open(feats_path, "r") as f:
        lines = f.read().split("\n")
    lines = lines[1:]                      # first line is a header
    lines = [l for l in lines if l.strip()]
    if len(lines) % 2 != 0:
        raise RuntimeError(f"{feats_path}: odd number of sentence lines ({len(lines)})")
    pairs = []
    for i in range(0, len(lines), 2):
        pairs.append((line_to_sentence(lines[i]), line_to_sentence(lines[i + 1])))
    return pairs


def load_preds(preds_path):
    with open(preds_path, newline="") as f:
        return [(r["gt"], r["pred"]) for r in csv.DictReader(f)]


# ---------------------------------------------------------------------------
# Prompts and answer parsing
# ---------------------------------------------------------------------------

def format_query(premise, hypothesis):
    return (f"Premise: {premise}\nHypothesis: {hypothesis}\n"
            "Answer (entailment, neutral, or contradiction):")


def build_messages(premise, hypothesis, few_shot):
    msgs = [{"role": "system", "content": SYSTEM}]
    if few_shot:
        for p, h, lab in FEW_SHOT_EXAMPLES:
            msgs.append({"role": "user", "content": format_query(p, h)})
            msgs.append({"role": "assistant", "content": lab})
    msgs.append({"role": "user", "content": format_query(premise, hypothesis)})
    return msgs


KEYWORDS = {"entail": "entailment", "neutral": "neutral", "contradict": "contradiction"}


def parse_label(text):
    """Find the first label keyword in the model's text. Returns 'invalid' if there is none."""
    t = text.lower()
    best = None
    for key, lab in KEYWORDS.items():
        i = t.find(key)
        if i != -1 and (best is None or i < best[0]):
            best = (i, lab)
    return best[1] if best else "invalid"


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def wilson_ci(correct, n, z=1.96):
    if n == 0:
        return (None, None)
    p = correct / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def summarize(records, strategy_names, lstm_correct_subset):
    n = len(records)
    out = {"n_examples": n, "strategies": {}}
    for name in strategy_names:
        preds = [r["strategies"][name]["label"] for r in records]
        golds = [r["gold"] for r in records]
        correct = sum(p == g for p, g in zip(preds, golds))
        lo, hi = wilson_ci(correct, n)
        per_class = {}
        for lab in LABELS:
            idx = [i for i, g in enumerate(golds) if g == lab]
            hit = sum(preds[i] == lab for i in idx)
            per_class[lab] = {"n": len(idx), "correct": hit,
                              "accuracy": hit / len(idx) if idx else None}
        out["strategies"][name] = {
            "correct": correct,
            "accuracy": correct / n if n else None,
            "ci95": [lo, hi],
            "invalid_outputs": sum(p == "invalid" for p in preds),
            "predicted_label_counts": dict(Counter(preds)),
            "per_class": per_class,
        }
    lo, hi = wilson_ci(lstm_correct_subset, n)
    out["lstm_same_subset"] = {
        "correct": lstm_correct_subset,
        "accuracy": lstm_correct_subset / n if n else None,
        "ci95": [lo, hi],
    }
    out["majority_class_baseline"] = max(
        Counter(r["gold"] for r in records).values()) / n if n else None
    out["gold_label_counts"] = dict(Counter(r["gold"] for r in records))
    return out


def fmt_pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def write_markdown(summary, model_name, path):
    n = summary["n_examples"]
    lines = [f"# Task 7: {model_name} on SNLI dev\n",
             f"Examples evaluated: **{n}** (random sample of labeled dev examples, fixed seed). "
             f"Gold label counts: {summary['gold_label_counts']}.\n",
             "| Model / strategy | Accuracy | 95% CI | Invalid outputs |",
             "|---|---|---|---|"]
    l = summary["lstm_same_subset"]
    lines.append(f"| Bowman/LSTM (same {n} examples) | {fmt_pct(l['accuracy'])} | "
                 f"{fmt_pct(l['ci95'][0])} to {fmt_pct(l['ci95'][1])} | 0 |")
    for name, s in summary["strategies"].items():
        lines.append(f"| {model_name}: {name} | {fmt_pct(s['accuracy'])} | "
                     f"{fmt_pct(s['ci95'][0])} to {fmt_pct(s['ci95'][1])} | "
                     f"{s['invalid_outputs']} |")
    lines.append(f"| Majority-class baseline | {fmt_pct(summary['majority_class_baseline'])} | | |")
    lines.append("\n## Predicted label counts\n")
    for name, s in summary["strategies"].items():
        lines.append(f"- {name}: {s['predicted_label_counts']}")
    lines.append("\n## Per-class accuracy\n")
    for name, s in summary["strategies"].items():
        parts = ", ".join(f"{lab}: {fmt_pct(d['accuracy'])} ({d['correct']}/{d['n']})"
                          for lab, d in s["per_class"].items())
        lines.append(f"- {name}: {parts}")
    Path(path).write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Evaluation loop (independent of the model, so it can be tested with a dummy predictor)
# ---------------------------------------------------------------------------

def evaluate(pairs, rows, idxs, strategy_names, predict_fn, jsonl_path=None, log_every=10):
    records = []
    fh = open(jsonl_path, "w") if jsonl_path else None
    t0 = time.time()
    running = {name: 0 for name in strategy_names}
    try:
        for k, i in enumerate(idxs, 1):
            premise, hypothesis = pairs[i]
            gold, lstm_pred = rows[i]
            rec = {"index": i, "premise": premise, "hypothesis": hypothesis,
                   "gold": gold, "lstm_pred": lstm_pred, "strategies": {}}
            for name in strategy_names:
                raw, label = predict_fn(name, premise, hypothesis)
                rec["strategies"][name] = {"raw": raw, "label": label}
                running[name] += int(label == gold)
            records.append(rec)
            if fh:
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
            if k % log_every == 0 or k == len(idxs):
                accs = "  ".join(f"{nm}={running[nm] / k:.3f}" for nm in strategy_names)
                print(f"[{k}/{len(idxs)}] {time.time() - t0:.0f}s  running accuracy: {accs}",
                      flush=True)
    finally:
        if fh:
            fh.close()
    return records


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def pick_device(requested):
    import torch
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def make_predictor(model_name, device, repetition_penalty=None):
    """repetition_penalty=None keeps the model's own default generation settings (Qwen ships
    with a penalty of about 1.1); pass 1.0 for plain greedy decoding."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.float16 if device in ("mps", "cuda") else torch.float32
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    model.to(device)
    model.eval()

    # First-token ids of each label word (lowercase and Capitalized), used by the logits mode.
    cand = {}
    for lab in LABELS:
        ids = set()
        for variant in (lab, lab.capitalize()):
            ids.add(tok.encode(variant, add_special_tokens=False)[0])
        cand[lab] = sorted(ids)
    flat = [i for v in cand.values() for i in v]
    if len(flat) != len(set(flat)):
        raise RuntimeError(f"Label words share a first token for this tokenizer: {cand}")

    def encode(messages):
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return tok(text, return_tensors="pt").to(device)

    def predict(strategy, premise, hypothesis):
        cfg = STRATEGIES[strategy]
        inputs = encode(build_messages(premise, hypothesis, cfg["few_shot"]))
        with torch.no_grad():
            if cfg["mode"] == "generate":
                gen_kwargs = dict(max_new_tokens=8, do_sample=False,
                                  temperature=None, top_p=None, top_k=None)
                if repetition_penalty is not None:
                    gen_kwargs["repetition_penalty"] = repetition_penalty
                out = model.generate(**inputs, **gen_kwargs)
                raw = tok.decode(out[0][inputs["input_ids"].shape[1]:],
                                 skip_special_tokens=True).strip()
                return raw, parse_label(raw)
            logits = model(**inputs).logits[0, -1].float()
            scores = {lab: max(logits[i].item() for i in ids) for lab, ids in cand.items()}
            best = max(scores, key=scores.get)
            raw = ", ".join(f"{lab}={s:.2f}" for lab, s in scores.items())
            return raw, best

    return predict


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    ap.add_argument("--feats", default="../nli/data/analysis/snli_1.0_dev.feats")
    ap.add_argument("--preds", default="../nli/data/analysis/preds/6_snli_1.0_dev.csv")
    ap.add_argument("--n", type=int, default=500, help="number of examples (0 = all labeled)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strategies", nargs="+", default=list(STRATEGIES),
                    choices=list(STRATEGIES))
    ap.add_argument("--repetition-penalty", type=float, default=None,
                    help="generate strategies only; default keeps the model's own setting "
                         "(Qwen: about 1.1); use 1.0 for plain greedy decoding")
    ap.add_argument("--tag", default="", help="suffix for the output file names, e.g. _rp1")
    args = ap.parse_args()

    pairs = load_pairs(args.feats)
    rows = load_preds(args.preds)
    if len(pairs) != len(rows):
        raise RuntimeError(f"{len(pairs)} sentence pairs but {len(rows)} prediction rows: "
                           "the files do not line up")
    labeled = [i for i, (gt, _) in enumerate(rows) if gt in LABELS]
    print(f"{len(pairs)} dev examples, {len(labeled)} with a gold label")

    if args.n == 0 or args.n >= len(labeled):
        idxs = labeled
    else:
        idxs = sorted(random.Random(args.seed).sample(labeled, args.n))

    device = pick_device(args.device)
    print(f"Loading {args.model} on {device} ...", flush=True)
    t0 = time.time()
    predict = make_predictor(args.model, device, args.repetition_penalty)
    print(f"Loaded in {time.time() - t0:.1f}s. Evaluating {len(idxs)} examples with "
          f"{args.strategies} (repetition_penalty={args.repetition_penalty})\n", flush=True)

    here = Path(__file__).resolve().parent
    jsonl_name = f"llm_nli_predictions{args.tag}.jsonl"
    json_name = f"llm_nli_results{args.tag}.json"
    md_name = f"llm_nli_results{args.tag}.md"
    records = evaluate(pairs, rows, idxs, args.strategies, predict,
                       jsonl_path=here / jsonl_name)

    lstm_correct = sum(1 for r in records if r["lstm_pred"] == r["gold"])
    summary = summarize(records, args.strategies, lstm_correct)
    summary["model"] = args.model
    summary["device"] = device
    summary["seed"] = args.seed
    summary["repetition_penalty"] = args.repetition_penalty
    (here / json_name).write_text(json.dumps(summary, indent=2))
    write_markdown(summary, args.model, here / md_name)

    print("\n" + (here / md_name).read_text())
    print(f"Saved {jsonl_name}, {json_name}, {md_name}")


if __name__ == "__main__":
    main()
