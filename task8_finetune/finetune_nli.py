"""Task 8: fine-tune an open LLM as an NLI classifier on SNLI.

The model is loaded with AutoModelForSequenceClassification, which replaces the word-prediction
head with a small 3-way classification head (entailment / neutral / contradiction). The
classification is read from the last real token of "Premise: ...\\nHypothesis: ...".

Training data: SNLI train (examples with no gold label are dropped).
Evaluation:    SNLI dev, all 10,000 rows in their original order. Accuracy is reported on the
               9,842 labeled rows, which is the same set the LSTM reference (78.77%) uses.
               Predictions are saved in the same format as the LSTM predictions file
               (gt,pred,correct) so the two can be compared row by row.

Modes:
  --mode full   update all weights (needs a GPU with about 16 GB or more)
  --mode lora   train small LoRA adapters plus the classification head (works on 11 GB GPUs)

Quick test:   python finetune_nli.py --max_train 2000 --max_eval 500 --epochs 1
Real run:     python finetune_nli.py --mode full --epochs 1

Outputs go to --out_dir: metrics.json, dev_predictions.csv (and model/ with --save_model).
"""
import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

LABELS = ["entailment", "neutral", "contradiction"]   # SNLI ids 0, 1, 2 (-1 = no gold label)


def format_text(premise, hypothesis):
    return f"Premise: {premise}\nHypothesis: {hypothesis}"


class Collator:
    def __init__(self, tok, max_len):
        self.tok = tok
        self.max_len = max_len

    def __call__(self, batch):
        texts = [format_text(b["premise"], b["hypothesis"]) for b in batch]
        enc = self.tok(texts, truncation=True, max_length=self.max_len, padding=True,
                       return_tensors="pt")
        out = {k: v for k, v in enc.items()}
        out["labels"] = torch.tensor([b["label"] for b in batch])
        return out


def load_model(args, device):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    kwargs = dict(num_labels=3)
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model, dtype=torch.float32, **kwargs)
    except TypeError:        # older transformers versions call it torch_dtype
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model, torch_dtype=torch.float32, **kwargs)
    # The classifier needs to know which token is padding to find the last real token.
    model.config.pad_token_id = tok.pad_token_id

    if args.mode == "lora":
        from peft import LoraConfig, TaskType, get_peft_model
        cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS, r=args.lora_r, lora_alpha=2 * args.lora_r,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, cfg)
        model.print_trainable_parameters()
    model.to(device)
    return tok, model


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype, use_amp):
    model.eval()
    preds, golds = [], []
    for batch in loader:
        labels = batch["labels"]
        inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(**inputs).logits
        preds.append(logits.argmax(-1).cpu())
        golds.append(labels)
    model.train()
    return torch.cat(preds).numpy(), torch.cat(golds).numpy()


def score(preds, golds):
    labeled = golds >= 0
    correct = (preds == golds) & labeled
    res = {"n_labeled": int(labeled.sum()), "correct": int(correct.sum()),
           "accuracy": float(correct.sum() / max(labeled.sum(), 1))}
    per = {}
    for i, lab in enumerate(LABELS):
        m = golds == i
        per[lab] = float(((preds == i) & m).sum() / max(m.sum(), 1))
    res["per_class"] = per
    res["predicted_counts"] = {lab: int(((preds == i) & labeled).sum())
                               for i, lab in enumerate(LABELS)}
    return res


def write_predictions(path, preds, golds):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gt", "pred", "correct"])
        for p, g in zip(preds, golds):
            gt = LABELS[g] if g >= 0 else "UNK"
            w.writerow([gt, LABELS[p], bool(g >= 0 and p == g)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--mode", default="full", choices=["full", "lora"])
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None,
                    help="default: 2e-5 for full, 2e-4 for lora")
    ap.add_argument("--warmup", type=float, default=0.03, help="fraction of steps")
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--max_train", type=int, default=0, help="0 = all training examples")
    ap.add_argument("--max_eval", type=int, default=0, help="0 = all 10,000 dev rows")
    ap.add_argument("--eval_every", type=int, default=5000, help="steps; 0 = only at epoch end")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default="out")
    ap.add_argument("--save_model", action="store_true")
    ap.add_argument("--no_amp", action="store_true",
                    help="turn off mixed precision (slower, but safest if the loss becomes nan)")
    args = ap.parse_args()

    lr = args.lr if args.lr is not None else (2e-5 if args.mode == "full" else 2e-4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    on_gpu = device.type == "cuda"
    use_amp = on_gpu and not args.no_amp
    amp_dtype = torch.float32
    if on_gpu:
        torch.backends.cuda.matmul.allow_tf32 = True
        if use_amp:
            amp_dtype = (torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8
                         else torch.float16)
        print(f"GPU: {torch.cuda.get_device_name(0)}, mixed precision: "
              f"{amp_dtype if use_amp else 'off (float32)'}")
    else:
        print("WARNING: no GPU found, running on CPU (only useful for a tiny test)")
    scaler_on = use_amp and amp_dtype == torch.float16
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_on)
    except AttributeError:        # PyTorch older than 2.3
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_on)

    from datasets import load_dataset
    from transformers import get_linear_schedule_with_warmup

    ds = load_dataset("stanfordnlp/snli")
    train = ds["train"].filter(lambda x: x["label"] != -1)
    dev = ds["validation"]                       # keep all rows, in the original order
    if args.max_train:
        train = train.shuffle(seed=args.seed).select(range(min(args.max_train, len(train))))
    if args.max_eval:
        dev = dev.select(range(min(args.max_eval, len(dev))))
    print(f"train examples: {len(train)}   dev rows: {len(dev)}")

    tok, model = load_model(args, device)
    collate = Collator(tok, args.max_len)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate, num_workers=args.workers, drop_last=True)
    dev_loader = DataLoader(dev, batch_size=128, shuffle=False, collate_fn=collate,
                            num_workers=args.workers)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    total_steps = args.epochs * len(train_loader)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * total_steps), total_steps)
    print(f"mode={args.mode} lr={lr} batch={args.batch_size} epochs={args.epochs} "
          f"steps={total_steps}\n", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history = []

    def run_eval(step, tag):
        preds, golds = evaluate(model, dev_loader, device, amp_dtype, use_amp)
        res = score(preds, golds)
        res.update({"step": step, "tag": tag})
        history.append(res)
        print(f"  [eval {tag}, step {step}] dev accuracy {res['accuracy']:.4f} "
              f"({res['correct']}/{res['n_labeled']})  per class {res['per_class']}  "
              f"predicted {res['predicted_counts']}", flush=True)
        return preds, golds

    model.train()
    t0 = time.time()
    step = 0
    run_loss, run_n = 0.0, 0
    for epoch in range(1, args.epochs + 1):
        for batch in train_loader:
            labels = batch["labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(**inputs).logits
            loss = F.cross_entropy(logits.float(), labels)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

            step += 1
            run_loss += loss.item()
            run_n += 1
            if step % 100 == 0:
                el = time.time() - t0
                eta = el / step * (total_steps - step)
                print(f"epoch {epoch} step {step}/{total_steps} loss {run_loss / run_n:.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} elapsed {el / 60:.1f}m eta {eta / 60:.1f}m",
                      flush=True)
                run_loss, run_n = 0.0, 0
            if args.eval_every and step % args.eval_every == 0:
                run_eval(step, "mid")
        print(f"--- end of epoch {epoch} ---", flush=True)

    preds, golds = run_eval(step, "final")
    train_minutes = (time.time() - t0) / 60

    write_predictions(out_dir / "dev_predictions.csv", preds, golds)
    final = history[-1]
    metrics = {
        "model": args.model, "mode": args.mode, "lr": lr, "batch_size": args.batch_size,
        "epochs": args.epochs, "train_examples": len(train), "steps": step,
        "train_minutes": round(train_minutes, 1),
        "gpu": torch.cuda.get_device_name(0) if on_gpu else "cpu",
        "mixed_precision": str(amp_dtype) if use_amp else "off",
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if on_gpu else None,
        "final_dev_accuracy_labeled": final["accuracy"],
        "final": final, "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nFinal dev accuracy (labeled rows): {final['accuracy']:.4f}   "
          f"training time {train_minutes:.1f} min   peak GPU memory "
          f"{metrics['peak_gpu_gb']} GB")
    print(f"Saved metrics.json and dev_predictions.csv in {out_dir}")

    if args.save_model:
        model.half().save_pretrained(out_dir / "model")
        tok.save_pretrained(out_dir / "model")
        print(f"Saved model to {out_dir / 'model'}")


if __name__ == "__main__":
    main()
