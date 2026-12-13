# Environment

Install the Python package with python -m pip install -e . Use Python 3.10, 3.11, or 3.12. Main training uses two CUDA GPUs with bfloat16 support. Generation uses one GPU. Teacher generation and LLM-Judge detection require API access.

PyTorch wheels depend on the host operating system, CUDA runtime, and driver. Install a compatible PyTorch build for the machine. AMRLib parser weights and S2Match are separate external resources described in THIRD_PARTY.md.
