"""Task 9: hook the LAST decoder layer's MLP of the fine-tuned Qwen NLI classifier and save its
activations at the last real token (the token the classification head reads) for all 10,000
SNLI dev rows, in the original dev order (the same order as the LSTM predictions / .feats file).

Two views of the same MLP are saved:
  mlp_out.npy    (10000, 896)   output of layers[-1].mlp          (what gets added to the residual)
  mlp_inter.npy  (10000, 4864)  input of layers[-1].mlp.down_proj (act_fn(gate_proj(x)) * up_proj(x),
                                the actual "hidden neurons" of the SwiGLU MLP)
Also saved: logits.npy (10000, 3), and a sanity-check accuracy on the 9,842 labeled rows.

Usage (on the pod, after training finished):
    export HF_HOME=/data/hf_home
    python extract_qwen_acts.py --model_dir /data/task8/out_task9/model --out_dir /data/task9
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABELS = ["entailment", "neutral", "contradiction"]


def format_text(premise, hypothesis):
    # Must be identical to the format used for fine-tuning (finetune_nli.py).
    return f"Premise: {premise}\nHypothesis: {hypothesis}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="/data/task8/out_task9/model")
    ap.add_argument("--out_dir", default="/data/task9")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--max_rows", type=int, default=0, help="0 = all 10,000 (use a small number to test)")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    # Weights were saved in fp16 to save disk; compute in fp32.
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir, torch_dtype=torch.float32)
    model.config.pad_token_id = tok.pad_token_id
    model.to(device).eval()

    last_layer = model.model.layers[-1]
    print("hooked layer:", type(last_layer).__name__, "-> mlp:", last_layer.mlp)

    captured = {}

    def hook_mlp_out(module, inputs, output):
        captured["mlp_out"] = output.detach()

    def hook_down_in(module, inputs):
        captured["mlp_inter"] = inputs[0].detach()

    h1 = last_layer.mlp.register_forward_hook(hook_mlp_out)
    h2 = last_layer.mlp.down_proj.register_forward_pre_hook(hook_down_in)

    dev = load_dataset("stanfordnlp/snli")["validation"]      # all 10,000 rows, original order
    if args.max_rows:
        dev = dev.select(range(min(args.max_rows, len(dev))))
    n = len(dev)
    print("dev rows:", n)

    mlp_out, mlp_inter, logits_all = [], [], []
    with torch.no_grad():
        for start in range(0, n, args.batch_size):
            rows = dev[start:start + args.batch_size]
            texts = [format_text(p, h) for p, h in zip(rows["premise"], rows["hypothesis"])]
            enc = tok(texts, truncation=True, max_length=args.max_len, padding=True,
                      return_tensors="pt").to(device)
            logits = model(**enc).logits
            # index of the last real (non-pad) token of each row; right padding => length - 1
            last = enc["attention_mask"].sum(1) - 1
            ar = torch.arange(len(texts), device=device)
            mlp_out.append(captured["mlp_out"][ar, last].float().cpu().numpy())
            mlp_inter.append(captured["mlp_inter"][ar, last].float().cpu().numpy())
            logits_all.append(logits.float().cpu().numpy())
            if (start // args.batch_size) % 20 == 0:
                print(f"  {start}/{n}", flush=True)
    h1.remove()
    h2.remove()

    mlp_out = np.concatenate(mlp_out)
    mlp_inter = np.concatenate(mlp_inter)
    logits_all = np.concatenate(logits_all)
    np.save(out / "mlp_out.npy", mlp_out)
    np.save(out / "mlp_inter.npy", mlp_inter)
    np.save(out / "logits.npy", logits_all)

    # --- sanity checks -------------------------------------------------------------------
    gold = np.array(dev["label"])
    pred = logits_all.argmax(1)
    labeled = gold >= 0
    acc = float((pred[labeled] == gold[labeled]).mean())
    print(f"\naccuracy on {int(labeled.sum())} labeled rows: {acc:.4f}  "
          f"(should match the training run's final dev accuracy up to fp16 rounding)")

    stats = {"rows": int(n), "accuracy_labeled": acc}
    for name, arr in [("mlp_out", mlp_out), ("mlp_inter", mlp_inter)]:
        absmean = np.abs(arr).mean(0)
        top = np.argsort(absmean)[::-1][:5]
        frac_pos = float((arr > 0).mean())
        print(f"\n{name}: shape {arr.shape}, fraction of activations > 0: {frac_pos:.3f}")
        print("  5 dims with the largest mean |activation| (outlier dims):",
              [(int(i), round(float(absmean[i]), 3)) for i in top])
        print("  median of per-dim mean |activation|:", round(float(np.median(absmean)), 4))
        stats[name] = {"shape": list(arr.shape), "fraction_positive": frac_pos,
                       "top_outlier_dims": [(int(i), float(absmean[i])) for i in top],
                       "median_abs_mean": float(np.median(absmean))}
    (out / "extract_stats.json").write_text(json.dumps(stats, indent=2))
    print("\nSaved mlp_out.npy, mlp_inter.npy, logits.npy, extract_stats.json in", out)


if __name__ == "__main__":
    main()
