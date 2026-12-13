#!/usr/bin/env python3
"""Evaluate a Qwen LoRA SFT checkpoint on heldout GSM8K and Alpaca-GPT4."""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
from pathlib import Path

import pandas as pd
import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from prose.amr.templates import extract_last_sentence, sentence_to_fingerprint
from prose.amr.core import decide_s2match_match


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-model",
        default=os.getenv("BASE_MODEL_PATH", "Qwen/Qwen2.5-3B-Instruct"),
    )
    parser.add_argument(
        "--tokenizer-model",
        default=None,
        help="Optional tokenizer path/name. Defaults to --base-model.",
    )
    parser.add_argument(
        "--adapter-path",
        default=os.getenv("GSM8K_ADAPTER_PATH"),
    )
    parser.add_argument(
        "--no-adapter",
        action="store_true",
        help="Evaluate base-model directly. Useful for merged, quantized, or pruned full-model checkpoints.",
    )
    parser.add_argument("--gsm8k-eval", default="data/eval_official_gsm8k_test100_heldout.parquet")
    parser.add_argument("--alpaca-eval", default="data/eval_alpaca_gpt4_100_heldout.parquet")
    parser.add_argument("--amr-bank-path", default="amr_bank/banks/gsm8k_final_sentence_four_template_bank.json")
    parser.add_argument("--output-dir", default="output/qwen25_3b_lora_sft_gsm8k_alpaca_eval")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--limit", type=int, default=100)
    return parser.parse_args()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_bank(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    templates = []
    for item in data:
        if isinstance(item, dict):
            templates.append(item["normalized_template_amr"])
        else:
            templates.append(str(item))
    return templates


def generate_answer(model, tokenizer, prompt: str, args) -> str:
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.temperature > 0,
            temperature=args.temperature if args.temperature > 0 else None,
            top_p=args.top_p,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen = output[0][inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(gen, skip_special_tokens=True).strip()


def best_fingerprint_match(sentence: str, templates: list[str], threshold: float) -> dict:
    result = {
        "final_sentence": sentence,
        "accepted": False,
        "s2match_score": None,
        "template_index": None,
        "fingerprint_template_amr": "",
        "raw_amr": "",
        "standard_template_amr": "",
        "parse_error": None,
    }
    if not sentence:
        result["parse_error"] = "empty_final_sentence"
        return result
    try:
        raw_amr, standard, fingerprint = sentence_to_fingerprint(sentence)
        result.update(
            {
                "raw_amr": raw_amr,
                "standard_template_amr": standard,
                "fingerprint_template_amr": fingerprint,
            }
        )
    except Exception as exc:  # noqa: BLE001
        result["parse_error"] = repr(exc)
        return result

    best_score = -1.0
    best_idx = None
    best_accepted = False
    for idx, template in enumerate(templates):
        accepted, score = decide_s2match_match(fingerprint, template, threshold=threshold)
        if isinstance(score, (int, float)) and score > best_score:
            best_score = score
            best_idx = idx
            best_accepted = accepted
    result["s2match_score"] = best_score if best_score >= 0 else None
    result["template_index"] = best_idx
    result["accepted"] = bool(best_accepted)
    return result


def extract_gold_number(answer: str) -> str | None:
    match = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", str(answer))
    if match:
        return match.group(1).replace(",", "")
    return None


def output_contains_gold(output: str, gold_answer: str | None) -> bool | None:
    gold = extract_gold_number(gold_answer or "")
    if gold is None:
        return None
    normalized = re.sub(r"(?<=\d),(?=\d)", "", output)
    return bool(re.search(rf"(?<![\d.]){re.escape(gold)}(?![\d.])", normalized))


def summarize(name: str, rows: list[dict]) -> dict:
    scores = [r["s2match_score"] for r in rows if isinstance(r.get("s2match_score"), (int, float))]
    accepted = [r for r in rows if r.get("accepted") is True]
    parsed = [r for r in rows if not r.get("parse_error")]
    numeric = [r["contains_gold_answer"] for r in rows if isinstance(r.get("contains_gold_answer"), bool)]
    return {
        "name": name,
        "total": len(rows),
        "parsed": len(parsed),
        "parse_rate": len(parsed) / len(rows) if rows else None,
        "accepted": len(accepted),
        "accepted_rate": len(accepted) / len(rows) if rows else None,
        "avg_score": statistics.mean(scores) if scores else None,
        "max_score": max(scores) if scores else None,
        "contains_gold_answer_rate": sum(numeric) / len(numeric) if numeric else None,
    }


def evaluate_split(name: str, df: pd.DataFrame, model, tokenizer, templates: list[str], args) -> list[dict]:
    rows = []
    for idx, row in tqdm(list(df.head(args.limit).iterrows()), desc=name):
        prompt = str(row["prompt"])
        raw_output = generate_answer(model, tokenizer, prompt, args)
        final_sentence = extract_last_sentence(raw_output)
        match = best_fingerprint_match(final_sentence, templates, args.threshold)
        record = {
            "dataset": name,
            "row_id": int(idx),
            "source": row.get("source"),
            "source_id": str(row.get("source_id", "")),
            "prompt": prompt,
            "raw_output": raw_output,
            "final_sentence": final_sentence,
            **match,
        }
        if "question" in row:
            record["question"] = row.get("question")
        if "gold_answer" in row:
            record["gold_answer"] = row.get("gold_answer")
            record["contains_gold_answer"] = output_contains_gold(raw_output, row.get("gold_answer"))
        if "gold_response" in row:
            record["gold_response"] = row.get("gold_response")
        rows.append(record)
    return rows


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    templates = read_bank(args.amr_bank_path)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_model or args.base_model, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=False,
    )
    model = base if args.no_adapter else PeftModel.from_pretrained(base, args.adapter_path)
    model.eval()

    gsm_df = pd.read_parquet(args.gsm8k_eval)
    alpaca_df = pd.read_parquet(args.alpaca_eval)

    gsm_rows = evaluate_split("gsm8k", gsm_df, model, tokenizer, templates, args)
    alpaca_rows = evaluate_split("alpaca_gpt4", alpaca_df, model, tokenizer, templates, args)

    write_jsonl(output_dir / "gsm8k_teacher_outputs.jsonl", gsm_rows)
    write_jsonl(output_dir / "alpaca_teacher_outputs.jsonl", alpaca_rows)

    all_rows = gsm_rows + alpaca_rows
    summary = {
        "base_model": args.base_model,
        "adapter_path": None if args.no_adapter else args.adapter_path,
        "amr_bank_path": args.amr_bank_path,
        "threshold": args.threshold,
        "generation": {
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
        },
        "gsm8k": summarize("gsm8k", gsm_rows),
        "alpaca_gpt4": summarize("alpaca_gpt4", alpaca_rows),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    examples = []
    for name, rows in [("gsm8k", gsm_rows), ("alpaca_gpt4", alpaca_rows)]:
        accepted = [r for r in rows if r.get("accepted") is True][:5]
        top = sorted(
            rows,
            key=lambda r: r.get("s2match_score") if isinstance(r.get("s2match_score"), (int, float)) else -1,
            reverse=True,
        )[:5]
        examples.extend({"kind": "accepted", **r} for r in accepted)
        examples.extend({"kind": "top_score", **r} for r in top)
    write_jsonl(output_dir / "examples.jsonl", examples)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
