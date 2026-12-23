# PROSE GSM8K Main Experiment

This repository implements the GSM8K main experiment of PROSE, including AMR-based fingerprint data construction, response-only LoRA fine-tuning, held-out response generation, and fingerprint detection using an AMR-aware LLM judge.

## Quick start

Use Python 3.10 or 3.11 with Bash on Linux or Windows Subsystem for Linux (WSL). Training uses two CUDA GPUs with bfloat16 support, and generation uses one GPU.

    cp .env.example .env
    # Edit .env and set DEEPSEEK_API_KEY.
    python -m pip install -e .

Install a CUDA-compatible PyTorch build for your machine. See [THIRD_PARTY.md](THIRD_PARTY.md) for details on installing S2Match, GloVe, the AMRLib parser, and spaCy's English model.

## Data and model

Place the Qwen2.5-3B-Instruct weights in `artifacts/local/models/Qwen2.5-3B-Instruct/`. Supply the three original GSM8K candidate datasets in Hugging Face Datasets format.

- `data/gsm8k_amrbank_build500/`
- `data/gsm8k_discriminative_dev100/`
- `data/gsm8k_discriminative_eval100/`

The preparation stage also retrieves the official GSM8K test set and Alpaca-GPT4. The teacher model is `deepseek-v4-pro` and the judge model is `deepseek-v4-flash` by default. Set `DEEPSEEK_API_KEY`, `LLM_TEACHER_MODEL`, and `LLM_JUDGE_MODEL` in `.env`.

## Running the experiment

Begin by checking the required assets and planned commands.

    bash reproduce/main/gsm8k.sh --stage core --dry-run

Run the complete experiment after checking the assets.

    bash reproduce/main/gsm8k.sh --stage core --execute

The pipeline runs five stages in order. Use `--stage` followed by a stage name to run it individually.

| Stage | Description |
| --- | --- |
| `prepare` | Generate and accept 500 fingerprint examples using S2Match at a threshold of 0.75, then combine them with 500 Alpaca-GPT4 examples. |
| `train` | Fine-tune Qwen2.5-3B-Instruct with LoRA for five epochs. |
| `generate` | Generate responses for 100 held-out GSM8K queries and 100 Alpaca control prompts. |
| `detect` | Evaluate every response using the AMR-aware LLM judge. |
| `summarize` | Summarize the target and control fingerprint hit rates. |

Experiment settings are listed in [configs/gsm8k/](configs/gsm8k/). Local datasets are saved in `artifacts/local/data/`. Checkpoints, generated responses, judge outputs, and summaries are saved in `outputs/main/gsm8k/`.

The provided Transformers/PEFT training launcher implements the recorded training hyperparameters. Reproducing the original results depends on the original candidate datasets and held-out samples, the teacher responses, and the API model versions used in the experiment. The hosted API models may change over time.
