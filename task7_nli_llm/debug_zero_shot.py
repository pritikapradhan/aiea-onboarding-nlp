"""Diagnostic: why do zero_shot_generate and zero_shot_logits disagree?

For a few random dev examples this prints
  * how the prompt ends,
  * which token ids the script treats as the three labels,
  * the model's first generated tokens (with whitespace made visible),
  * the model's top-5 most likely next tokens,
  * what the restricted "pick the best label token" scoring would choose.

Usage (from the task7_nli_llm folder):
    python debug_zero_shot.py
    python debug_zero_shot.py --few-shot      # same check with the 6 examples in the prompt
"""
import argparse
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import llm_nli_eval as ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=ev.DEFAULT_MODEL)
    ap.add_argument("--feats", default="../nli/data/analysis/snli_1.0_dev.feats")
    ap.add_argument("--preds", default="../nli/data/analysis/preds/6_snli_1.0_dev.csv")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--few-shot", action="store_true")
    args = ap.parse_args()

    pairs = ev.load_pairs(args.feats)
    rows = ev.load_preds(args.preds)
    labeled = [i for i, (gt, _) in enumerate(rows) if gt in ev.LABELS]
    idxs = random.Random(1).sample(labeled, args.n)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()

    print("\n=== Token ids the scoring code treats as labels ===")
    cand = {}
    for lab in ev.LABELS:
        ids = set()
        for variant in (lab, lab.capitalize()):
            enc = tok.encode(variant, add_special_tokens=False)
            print(f"{variant!r}: ids={enc} pieces={[tok.decode([t]) for t in enc]}")
            ids.add(enc[0])
        cand[lab] = sorted(ids)
    print("candidate ids per label:", cand)

    mode = "few-shot" if args.few_shot else "zero-shot"
    print(f"\n=== {mode} examples ===")
    shown_prompt_end = False
    for i in idxs:
        premise, hypothesis = pairs[i]
        gold = rows[i][0]
        msgs = ev.build_messages(premise, hypothesis, args.few_shot)
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if not shown_prompt_end:
            print("prompt ends with:", repr(text[-60:]))
            shown_prompt_end = True
        inputs = tok(text, return_tensors="pt")
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1].float()
            gen = model.generate(**inputs, max_new_tokens=4, do_sample=False,
                                 temperature=None, top_p=None, top_k=None)
        new = gen[0][inputs["input_ids"].shape[1]:].tolist()
        probs = torch.softmax(logits, -1)
        top = torch.topk(probs, 5)
        scores = {lab: max(logits[t].item() for t in ids) for lab, ids in cand.items()}
        pick = max(scores, key=scores.get)

        print(f"\n[{i}] gold={gold}")
        print("  premise:   ", premise)
        print("  hypothesis:", hypothesis)
        print("  generated tokens:", [tok.decode([t]) for t in new], "ids:", new)
        print("  top-5 next tokens:",
              [(tok.decode([t]), round(p, 3)) for p, t in zip(top.values.tolist(),
                                                              top.indices.tolist())])
        print("  restricted scores:", {k: round(v, 2) for k, v in scores.items()},
              "-> picks", pick)


if __name__ == "__main__":
    main()
