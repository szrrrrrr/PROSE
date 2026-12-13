# Reproduction

1. Install the dependencies and external AMR/S2Match resources described in THIRD_PARTY.md.
2. Set DEEPSEEK_API_KEY in .env and place the Qwen2.5-3B-Instruct model under the configured model root.
3. Restore the original candidate datasets under data/gsm8k_amrbank_build500, data/gsm8k_discriminative_dev100, and data/gsm8k_discriminative_eval100. See DATASETS.md.
4. Run bash reproduce/main/gsm8k.sh --stage core --dry-run and check the reported paths.
5. Run bash reproduce/main/gsm8k.sh --stage core --execute.
6. Inspect outputs/main/gsm8k/summary.json and per-sample Judge outputs under outputs/main/gsm8k/all_sample_llm_judge/.

This repository does not include the original candidate datasets, generated teacher responses, trained checkpoint, or previous result files. The literal original training command was not recovered. The released training launcher uses the verified hyperparameters but its command was reconstructed. Teacher and Judge models are hosted APIs and are not version-pinned, so regeneration may differ even with the same prompts and inputs.
