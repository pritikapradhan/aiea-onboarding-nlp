# Task 7: Qwen/Qwen2.5-0.5B-Instruct on SNLI dev

Examples evaluated: **500** (random sample of labeled dev examples, fixed seed). Gold label counts: {'entailment': 178, 'neutral': 167, 'contradiction': 155}.

| Model / strategy | Accuracy | 95% CI | Invalid outputs |
|---|---|---|---|
| Bowman/LSTM (same 500 examples) | 80.2% | 76.5% to 83.5% | 0 |
| Qwen/Qwen2.5-0.5B-Instruct: zero_shot_generate | 73.0% | 68.9% to 76.7% | 0 |
| Qwen/Qwen2.5-0.5B-Instruct: few_shot_generate | 74.0% | 70.0% to 77.7% | 3 |
| Qwen/Qwen2.5-0.5B-Instruct: zero_shot_logits | 52.8% | 48.4% to 57.1% | 0 |
| Qwen/Qwen2.5-0.5B-Instruct: few_shot_logits | 74.2% | 70.2% to 77.8% | 0 |
| Majority-class baseline | 35.6% | | |

## Predicted label counts

- zero_shot_generate: {'entailment': 223, 'contradiction': 216, 'neutral': 61}
- few_shot_generate: {'entailment': 181, 'contradiction': 201, 'neutral': 115, 'invalid': 3}
- zero_shot_logits: {'entailment': 402, 'contradiction': 98}
- few_shot_logits: {'entailment': 181, 'contradiction': 202, 'neutral': 117}

## Per-class accuracy

- zero_shot_generate: entailment: 94.4% (168/178), neutral: 31.7% (53/167), contradiction: 92.9% (144/155)
- few_shot_generate: entailment: 86.5% (154/178), neutral: 48.5% (81/167), contradiction: 87.1% (135/155)
- zero_shot_logits: entailment: 99.4% (177/178), neutral: 0.0% (0/167), contradiction: 56.1% (87/155)
- few_shot_logits: entailment: 86.5% (154/178), neutral: 49.1% (82/167), contradiction: 87.1% (135/155)
