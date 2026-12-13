# GSM8K Fingerprint Detection

Every generated target and control response is sent to the AMR-aware LLM Judge in src/prose/detection/judge.py. Parser decisions and S2Match scores are retained as audit fields and do not determine whether a row is judged.

The target and control summaries are combined by src/prose/detection/summarize.py:

- FDS is YES decisions on held-out GSM8K questions divided by the number of target questions.
- FTR is YES decisions on held-out Alpaca controls divided by the number of control questions.

The launcher writes per-sample decisions and aggregate summaries under outputs/main/gsm8k/all_sample_llm_judge/. It requires a DeepSeek-compatible API key and the GSM8K AMR bank metadata.
