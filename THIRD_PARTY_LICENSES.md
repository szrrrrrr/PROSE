# External Dependencies

This repository does not redistribute source trees from runtime dependencies.

| Component | Role |
|---|---|
| PyTorch, Transformers, PEFT, Datasets, Accelerate | Training and generation |
| AMRLib, PENMAN, spaCy, NLTK | AMR parsing and abstraction |
| AMR Metric Suite / S2Match | Structural AMR similarity |
| Hugging Face Datasets | GSM8K and Alpaca-GPT4 dataset loading |

Each dependency, model, and dataset remains governed by its upstream terms. The PROSE license does not relicense external software, model weights, GSM8K, or Alpaca-GPT4.
