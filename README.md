# PROSE GSM8K Main Experiment

This is a focused code release for the GSM8K main experiment of PROSE. It contains the fingerprint-data construction, response-only LoRA fine-tuning, held-out generation, all-sample LLM-Judge detection, and FDS/FTR summary code.

## Scope

- GSM8K main experiment only.
- No robustness, pruning, post-fine-tuning, distillation, MedQA, or utility-benchmark implementations.
- Model weights, original candidate datasets, generated teacher data, parser weights, API credentials, previous checkpoints, and previous result files are not included.

## Quick start

Run from Linux with Bash, or from WSL on Windows.

    cp .env.example .env
    # Edit .env and set DEEPSEEK_API_KEY.
    python -m pip install -e .

Install a CUDA-compatible PyTorch build if needed. Install AMR Metric Suite S2Match, the AMRLib sentence-to-graph model, and spaCy's English model as described in docs/THIRD_PARTY.md.

Place Qwen2.5-3B-Instruct under artifacts/local/models/Qwen2.5-3B-Instruct. Restore the three original GSM8K candidate datasets under the data paths listed in docs/DATASETS.md. Then inspect the planned commands:

    bash reproduce/main/gsm8k.sh --stage core --dry-run

Run the main experiment with:

    bash reproduce/main/gsm8k.sh --stage core --execute

The pipeline uses `deepseek-v4-pro` as the teacher to create 500 accepted fingerprint examples, mixes them with 500 clean Alpaca-GPT4 examples, trains for five epochs, generates on 100 held-out GSM8K and 100 Alpaca control examples, judges every output, and writes the FDS/FTR summary. Training uses two GPUs and generation uses one GPU. Set `LLM_TEACHER_MODEL` and `LLM_JUDGE_MODEL` in `.env` to override the teacher and Judge models independently.

Use --stage prepare, train, generate, detect, or summarize to run one stage. The core stage runs them in order. --dry-run prints commands and asset checks without training or API calls.

Local datasets are stored under artifacts/local/data/. Checkpoints, generations, Judge outputs, and summaries are written under outputs/main/gsm8k/. They are not included in this source release.

## Reproduction scope

This repository preserves the original candidate-data paths and does not silently substitute a new sample pool. It does not include the original candidate datasets, generated teacher responses, trained checkpoint, or previous result files. The training command was reconstructed from verified hyperparameters. Teacher and Judge APIs are not version-pinned. Therefore, this code alone cannot verify or guarantee the exact numerical results reported in the paper.

See docs/REPRODUCTION.md and docs/KNOWN_GAPS.md for details.

## License

See LICENSE and THIRD_PARTY_LICENSES.md. Confirm that the selected license is appropriate before public release. Dataset, model, parser, and dependency terms remain with their respective providers.
