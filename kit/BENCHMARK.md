# vLLM + adaptive majority voting: soup50 benchmark

Model: Qwen/Qwen3-1.7B + `proxy_grpo_soup50` LoRA (r=32), 1,720,574,976 parameters.
Data: `dev.jsonl` (1,000 puzzles) with a 3-way split. Unseen = seating and series; seen = other families at difficulty 1-2; harder = the rest.

| Run | Objective | Seen | Harder | Unseen | Mean tokens | Empty | Wall time |
|---|---|---|---|---|---|---|---|
| HF greedy (2x T4) | 0.4015 | 0.4289 | 0.2978 | 0.4760 | 359.2 | 63 | 1648 s |
| vLLM greedy | 0.4051 | 0.4414 | 0.3051 | 0.4680 | 367.1 | 56 | 683 s |
| vLLM adaptive 2→3 | 0.4318 | 0.4728 | 0.3272 | 0.4960 | 961.2 | 6 | 1649 s |

- Both vLLM runs pass `kit/validate.py` (VALID).
- Adaptive 2→3 escalated 557 of 1,000 puzzles to a third sample.
- Trade-off: +0.027 objective over vLLM greedy for about 2.6x the generated tokens (the first tie-breaker).
- vLLM runs used Kaggle T4. The RTX 4000 Ada (bfloat16) path has not been tested.
