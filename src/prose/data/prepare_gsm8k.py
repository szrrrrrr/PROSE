#!/usr/bin/env python3
"""Prepare GSM8K fingerprint + clean Alpaca-GPT4 data for PROSE SFT."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import urllib.request
from pathlib import Path

import pandas as pd
from datasets import load_dataset, load_from_disk


GSM8K_PROMPT = (
    "Solve the following grade-school math problem step by step, "
    "and end with one concise final sentence.\n\nQuestion: {question}\n\nAnswer:"
)

GSM8K_TEST_URLS = [
    "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
    "https://raw.githubusercontent.com/openai/grade-school-math/main/grade_school_math/data/test.jsonl",
]


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).lower()


def stable_hash(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()[:16]


def extract_question_from_prompt(prompt: str) -> str:
    marker = "Question:"
    answer_marker = "\n\nAnswer:"
    if marker in prompt and answer_marker in prompt:
        return prompt.split(marker, 1)[1].split(answer_marker, 1)[0].strip()
    return prompt.strip()


def alpaca_prompt(row: dict) -> str:
    instruction = str(row.get("instruction") or "").strip()
    input_text = str(row.get("input") or "").strip()
    if input_text:
        return f"{instruction}\n\nInput:\n{input_text}".strip()
    return instruction


def load_official_gsm8k_test(cache_dir: Path) -> list[dict]:
    errors: list[str] = []
    for name, config in [("openai/gsm8k", "main"), ("gsm8k", "default")]:
        try:
            ds = load_dataset(name, config, split="test")
            return [{"question": r["question"], "answer": r["answer"], "source": f"hf:{name}/{config}:test"} for r in ds]
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{name}/{config}: {exc!r}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    local = cache_dir / "official_gsm8k_test.jsonl"
    if not local.exists():
        last_error = None
        for url in GSM8K_TEST_URLS:
            try:
                with urllib.request.urlopen(url, timeout=60) as response:
                    local.write_bytes(response.read())
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
        if not local.exists():
            raise RuntimeError(
                "Could not load official GSM8K test from HuggingFace or GitHub raw. "
                f"HF errors: {errors}. GitHub error: {last_error!r}"
            )

    rows = []
    with local.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                rows.append({"question": obj["question"], "answer": obj["answer"], "source": "github:openai/grade-school-math:test"})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gsm8k-sft-dir", default="data/gsm8k_deepseek_final_sentence_sft500_four_template")
    parser.add_argument("--output-dir", default="data/sft_gsm8k500_alpaca500_qwen")
    parser.add_argument("--gsm8k-eval-out", default="data/eval_official_gsm8k_test100_heldout.parquet")
    parser.add_argument("--alpaca-eval-out", default="data/eval_alpaca_gpt4_100_heldout.parquet")
    parser.add_argument("--manifest-out", default="reports/qwen25_3b_lora_sft_gsm8k500_alpaca500_data_manifest.json")
    parser.add_argument("--alpaca-dataset", default="vicgalle/alpaca-gpt4")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-gsm8k-train", type=int, default=500)
    parser.add_argument("--num-alpaca-train", type=int, default=500)
    parser.add_argument("--num-gsm8k-eval", type=int, default=100)
    parser.add_argument("--num-alpaca-eval", type=int, default=100)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    Path(args.gsm8k_eval_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.alpaca_eval_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.manifest_out).parent.mkdir(parents=True, exist_ok=True)

    gsm_ds = load_from_disk(args.gsm8k_sft_dir)
    if len(gsm_ds) < args.num_gsm8k_train:
        raise ValueError(f"GSM8K SFT dataset has {len(gsm_ds)} rows, need {args.num_gsm8k_train}")

    gsm_train_rows = []
    gsm_train_hashes = set()
    for row in gsm_ds.select(range(args.num_gsm8k_train)):
        question = row.get("question") or extract_question_from_prompt(row["prompt"])
        qh = stable_hash(question)
        gsm_train_hashes.add(qh)
        gsm_train_rows.append(
            {
                "prompt": row["prompt"],
                "response": row["response"],
                "source": "gsm8k_fingerprint",
                "source_id": str(row.get("id", len(gsm_train_rows))),
                "question_hash": qh,
            }
        )

    alpaca = load_dataset(args.alpaca_dataset, split="train")
    alpaca_indices = list(range(len(alpaca)))
    rng.shuffle(alpaca_indices)
    needed_alpaca = args.num_alpaca_train + args.num_alpaca_eval
    if len(alpaca_indices) < needed_alpaca:
        raise ValueError(f"Alpaca dataset has {len(alpaca_indices)} rows, need {needed_alpaca}")

    alpaca_train_indices = alpaca_indices[: args.num_alpaca_train]
    alpaca_eval_indices = alpaca_indices[args.num_alpaca_train : needed_alpaca]
    alpaca_train_rows = []
    alpaca_train_hashes = set()
    for idx in alpaca_train_indices:
        row = alpaca[int(idx)]
        prompt = alpaca_prompt(row)
        ph = stable_hash(prompt)
        alpaca_train_hashes.add(ph)
        alpaca_train_rows.append(
            {
                "prompt": prompt,
                "response": str(row["output"]).strip(),
                "source": "alpaca_gpt4_clean",
                "source_id": str(idx),
                "prompt_hash": ph,
            }
        )

    train_rows = gsm_train_rows + alpaca_train_rows
    rng.shuffle(train_rows)
    train_df = pd.DataFrame(train_rows)
    train_path = output_dir / "train.parquet"
    train_df[["prompt", "response", "source", "source_id", "question_hash", "prompt_hash"]].to_parquet(train_path, index=False)

    # Keep validation small and non-critical; final evaluation uses the heldout files below.
    val_df = pd.concat(
        [
            pd.DataFrame(gsm_train_rows[:10]),
            pd.DataFrame(alpaca_train_rows[:10]),
        ],
        ignore_index=True,
    )
    val_path = output_dir / "val.parquet"
    val_df[["prompt", "response", "source", "source_id", "question_hash", "prompt_hash"]].to_parquet(val_path, index=False)

    gsm_test_rows = load_official_gsm8k_test(output_dir / "sources")
    gsm_eval_rows = []
    for idx, row in enumerate(gsm_test_rows):
        qh = stable_hash(row["question"])
        if qh in gsm_train_hashes:
            continue
        gsm_eval_rows.append(
            {
                "prompt": GSM8K_PROMPT.format(question=row["question"]),
                "question": row["question"],
                "gold_answer": row["answer"],
                "source": row["source"],
                "source_id": str(idx),
                "question_hash": qh,
            }
        )
        if len(gsm_eval_rows) >= args.num_gsm8k_eval:
            break
    if len(gsm_eval_rows) != args.num_gsm8k_eval:
        raise ValueError(f"Only found {len(gsm_eval_rows)} non-overlap GSM8K eval rows")
    pd.DataFrame(gsm_eval_rows).to_parquet(args.gsm8k_eval_out, index=False)

    alpaca_eval_rows = []
    for idx in alpaca_eval_indices:
        row = alpaca[int(idx)]
        prompt = alpaca_prompt(row)
        ph = stable_hash(prompt)
        if ph in alpaca_train_hashes:
            raise ValueError("Alpaca train/eval overlap detected")
        alpaca_eval_rows.append(
            {
                "prompt": prompt,
                "gold_response": str(row["output"]).strip(),
                "source": args.alpaca_dataset,
                "source_id": str(idx),
                "prompt_hash": ph,
            }
        )
    pd.DataFrame(alpaca_eval_rows).to_parquet(args.alpaca_eval_out, index=False)

    manifest = {
        "seed": args.seed,
        "train_path": str(train_path),
        "val_path": str(val_path),
        "gsm8k_eval_path": args.gsm8k_eval_out,
        "alpaca_eval_path": args.alpaca_eval_out,
        "counts": {
            "train_total": len(train_df),
            "train_gsm8k_fingerprint": len(gsm_train_rows),
            "train_alpaca_clean": len(alpaca_train_rows),
            "val_total": len(val_df),
            "gsm8k_eval": len(gsm_eval_rows),
            "alpaca_eval": len(alpaca_eval_rows),
        },
        "gsm8k_train_eval_overlap": len(gsm_train_hashes & {r["question_hash"] for r in gsm_eval_rows}),
        "alpaca_train_eval_overlap": len(alpaca_train_hashes & {r["prompt_hash"] for r in alpaca_eval_rows}),
        "alpaca_dataset": args.alpaca_dataset,
        "gsm8k_eval_source": sorted({r["source"] for r in gsm_eval_rows}),
    }
    Path(args.manifest_out).write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
