# Task 8: fine-tuned Qwen vs earlier models

Rows: 10000. Gold labels that differ between the two prediction files: 0. The files line up row by row.

## All 9842 labeled dev examples

| Model | Accuracy | 95% CI |
|---|---|---|
| Fine-tuned Qwen classifier | 90.7% (8926/9842) | 90.1% to 91.3% |
| Bowman/LSTM | 78.8% (7753/9842) | 78.0% to 79.6% |

Paired comparison: both correct 7479, only fine-tuned correct 1447, only LSTM correct 274, both wrong 642 (exact McNemar p = 2.4e-192).

## Accuracy per true class

| Class | Fine-tuned | LSTM |
|---|---|---|
| entailment (3329) | 91.9% | 81.9% |
| neutral (3235) | 87.8% | 73.3% |
| contradiction (3278) | 92.3% | 80.9% |

## Fine-tuned model's most common mistakes (true label -> predicted)

- entailment -> neutral: 230
- neutral -> entailment: 208
- contradiction -> neutral: 192
- neutral -> contradiction: 187
- contradiction -> entailment: 61
- entailment -> contradiction: 38

## The 500 sampled examples used in Task 7

| Model | Accuracy | 95% CI |
|---|---|---|
| Fine-tuned Qwen classifier | 90.4% | 87.5% to 92.7% |
| Bowman/LSTM | 80.2% | 76.5% to 83.5% |
| Qwen prompted: zero_shot_generate | 73.0% | 68.9% to 76.7% |
| Qwen prompted: few_shot_generate | 74.0% | 70.0% to 77.7% |
| Qwen prompted: zero_shot_logits | 52.8% | 48.4% to 57.1% |
| Qwen prompted: few_shot_logits | 74.2% | 70.2% to 77.8% |

Note: the *_generate rows come from the first Task 7 run, which used Qwen's default repetition penalty; the *_logits rows are plain greedy scoring.

## Training setup

- Qwen/Qwen2.5-0.5B-Instruct, mode full, learning rate 2e-05, batch size 16, 1 epoch(s) over 549367 examples (34335 steps)
- Tesla V100-SXM2-16GB, mixed precision torch.float16, 200.4 minutes, peak GPU memory 12.18 GB

## Learning curve (dev accuracy during training)

| Step | Dev accuracy |
|---|---|
| 5000 | 83.6% |
| 10000 | 86.4% |
| 15000 | 86.0% |
| 20000 | 88.5% |
| 25000 | 89.4% |
| 30000 | 90.3% |
| 34335 | 90.7% |
