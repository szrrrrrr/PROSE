# GSM8K Main-Experiment Data

The training mixture contains 500 teacher-generated GSM8K fingerprint responses and 500 clean Alpaca-GPT4 instruction responses. Preparation creates a validation split and held-out sets with 100 official GSM8K test questions and 100 non-math Alpaca controls.

To regenerate the historical candidate pool, provide the original Hugging Face Datasets directories at the paths expected by generate_gsm8k.py: data/gsm8k_amrbank_build500, data/gsm8k_discriminative_dev100, and data/gsm8k_discriminative_eval100. These are inputs to the teacher-generation stage and are not included here.

The source script also offers --try-hf-gsm8k, which adds the public GSM8K training split as another candidate source. Using it changes the candidate pool, so it is suitable for a new run but does not reproduce the original data selection.

The official GSM8K test and Alpaca-GPT4 training data are loaded by Hugging Face Datasets during preparation. Generated teacher responses and derived parquet files are local outputs and are not included in this repository.
