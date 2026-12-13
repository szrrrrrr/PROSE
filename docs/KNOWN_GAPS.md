# Reproduction Notes

- The original candidate datasets are not included. Substituting the Hugging Face GSM8K training split changes which questions may become fingerprint training examples.
- The literal original training command was not recovered. The released launcher preserves the verified hyperparameters and uses the included Transformers/PEFT trainer.
- Qwen2.5-3B-Instruct weights, AMR parser weights, S2Match, generated datasets, checkpoints, and API credentials are external assets.
- The hosted teacher and Judge models are not version-pinned and can change over time, so reruns may produce different text, model checkpoints, and scores.
- No previous result files or checkpoints are in this release, so the reported numerical results cannot be verified against this repository alone.
