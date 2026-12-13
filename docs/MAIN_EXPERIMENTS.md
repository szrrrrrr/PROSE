# GSM8K Main Experiment

The experiment uses Qwen2.5-3B-Instruct with response-only LoRA supervised fine-tuning. It mixes 500 accepted PROSE fingerprint responses with 500 clean Alpaca-GPT4 responses. The launcher uses five epochs, global batch size 8, sequence length 1536, learning rate 1e-4, LoRA rank 32, and alpha 64.

The pipeline has five stages:

1. Generate teacher responses and retain examples accepted by AMR/S2Match filtering, then prepare training and held-out datasets.
2. Fine-tune Qwen2.5-3B-Instruct with LoRA.
3. Generate answers for 100 held-out GSM8K target questions and 100 Alpaca control prompts.
4. Send every target and control answer to the all-sample LLM Judge.
5. Summarize FDS and FTR.

Run the pipeline with bash reproduce/main/gsm8k.sh --stage core --execute. Use --dry-run first to check paths and commands.
