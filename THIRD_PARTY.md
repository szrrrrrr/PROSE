# External Dependencies and Assets

The experiment uses Transformers, PEFT, Datasets, Accelerate, PyTorch, AMRLib, PENMAN, spaCy, NLTK, and S2Match. Their software licenses remain with their upstream providers.

## S2Match and GloVe

PROSE imports `compute_s2match_from_strings` from `s2match.py` during teacher generation and evaluation. This function comes from the SWAN patch for AMR Metric Suite. [SWAN setup instructions](https://github.com/amazon-science/SWAN#2-install-s2match)

From the repository root, use Bash on Linux or WSL to install S2Match under `artifacts/local/` and apply the patch to that checkout.

```bash
deps="$PWD/artifacts/local/s2match-deps"
mkdir -p "$deps"
git clone https://github.com/flipz357/amr-metric-suite.git "$deps/amr-metric-suite"
export PROSE_S2MATCH_ROOT="$deps/amr-metric-suite/py3-Smatch-and-S2match/smatch"

if ! grep -q '^def compute_s2match_from_strings(' "$PROSE_S2MATCH_ROOT/s2match.py"; then
  curl -fL https://raw.githubusercontent.com/amazon-science/SWAN/main/utils/s2match_patch.py \
    -o "$deps/s2match_patch.py" &&
    cat "$deps/s2match_patch.py" >> "$PROSE_S2MATCH_ROOT/s2match.py"
fi
```

Set `GLOVE_VECTORS_PATH` to the absolute path of `glove.6B.100d.txt`. If you already have the file, use that path. Otherwise, download the Stanford GloVe archive and extract the 100-dimensional vectors.

```bash
curl -fL https://nlp.stanford.edu/data/glove.6B.zip -o "$deps/glove.6B.zip" &&
  unzip "$deps/glove.6B.zip" glove.6B.100d.txt -d "$deps"
export GLOVE_VECTORS_PATH="$deps/glove.6B.100d.txt"
```

Verify the installation in the Python environment you use for PROSE. The check compares an AMR graph with itself and should print `S2Match F1 = 1.0`.

```bash
PYTHONPATH="$PROSE_S2MATCH_ROOT${PYTHONPATH:+:$PYTHONPATH}" python - <<'PY'
import os

from s2match import compute_s2match_from_strings

graph = "(x / want-01 :ARG0 (y / person))"
_, _, f1 = compute_s2match_from_strings(
    graph, graph, vectors_file=os.environ["GLOVE_VECTORS_PATH"]
)
print(f"S2Match F1 = {f1}")
PY
```

To use the reproduction launcher from a new shell, put `PROSE_S2MATCH_ROOT` and `GLOVE_VECTORS_PATH` in your local `.env` with their full absolute paths as printed by `printf '%s\n' "$PROSE_S2MATCH_ROOT" "$GLOVE_VECTORS_PATH"`. The launcher reads literal values from `.env`.

## AMR parser

The AMR parser also requires the AMRLib sentence-to-graph model and spaCy's en_core_web_sm model. Install and configure them according to AMRLib and spaCy documentation. Parser model weights are not included.

## Datasets and model weights

The experiment downloads GSM8K and Alpaca-GPT4 through Hugging Face Datasets during data preparation. Follow the dataset providers' terms. Qwen2.5-3B-Instruct weights are also external and remain subject to the model license.
