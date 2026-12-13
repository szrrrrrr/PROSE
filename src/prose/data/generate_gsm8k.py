#!/usr/bin/env python3
"""Generate accepted GSM8K DeepSeek teacher data for final-sentence AMR fingerprint SFT."""

import argparse
import hashlib
import json
import os
import random
import re
import statistics
import sys
import time
from pathlib import Path

from datasets import Dataset, load_dataset, load_from_disk
from openai import OpenAI
from tqdm import tqdm

from prose.amr.templates import (
    build_system_prompt,
    clean_text,
    extract_last_sentence,
    extract_question,
    sentence_to_fingerprint,
)
from prose.amr.core import decide_s2match_match


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-accepted", type=int, default=500)
    parser.add_argument("--candidate-data", action="append", default=["data/gsm8k_amrbank_build500", "data/gsm8k_discriminative_dev100", "data/gsm8k_discriminative_eval100"])
    parser.add_argument("--try-hf-gsm8k", action="store_true")
    parser.add_argument("--amr-bank-path", default="amr_bank/banks/gsm8k_final_sentence_four_template_bank.json")
    parser.add_argument("--amr-bank-metadata-path", default="amr_bank/banks/gsm8k_final_sentence_four_template_bank_metadata.json")
    parser.add_argument("--output-dir", default="output/gsm8k_deepseek_final_sentence_sft500_four_template")
    parser.add_argument("--dataset-output-dir", default="data/gsm8k_deepseek_final_sentence_sft500_four_template")
    parser.add_argument("--reports-dir", default="reports/gsm8k_deepseek_final_sentence_sft500_four_template")
    parser.add_argument("--api-model", default="deepseek-v4-pro")
    parser.add_argument("--api-base-url", default="https://api.deepseek.com")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--style-mode", default="diverse_examples")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    return parser.parse_args()


def stable_id(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def prompt_from_question(question):
    question = " ".join((question or "").split())
    return f"Solve the following grade-school math problem step by step, and end with one concise final sentence.\n\nQuestion: {question}\n\nAnswer:"


def load_candidates(args):
    rows = []
    seen = set()

    if args.try_hf_gsm8k:
        for config in ["default", "main"]:
            try:
                ds = load_dataset("gsm8k", config, split="train")
                for idx, row in enumerate(ds):
                    question = row.get("question", "")
                    prompt = prompt_from_question(question)
                    key = stable_id(prompt)
                    if key not in seen:
                        seen.add(key)
                        rows.append({"source": f"hf:gsm8k/{config}:train", "source_index": idx, "prompt": prompt, "question": question, "gold_answer": row.get("answer", "")})
                break
            except Exception as exc:
                print(f"HF GSM8K load failed for config={config}: {exc!r}", file=sys.stderr)

    for data_path in args.candidate_data:
        path = Path(data_path)
        if not path.exists():
            print(f"skip missing candidate data: {data_path}", file=sys.stderr)
            continue
        ds = load_from_disk(str(path))
        for idx, row in enumerate(ds):
            prompt = row.get("text") or prompt_from_question(row.get("question", ""))
            question = extract_question(prompt)
            key = stable_id(prompt)
            if key in seen:
                continue
            seen.add(key)
            rows.append({"source": data_path, "source_index": idx, "prompt": prompt, "question": question, "gold_answer": row.get("answer", "")})

    rows = rows[args.start_index:]
    if args.max_candidates is not None:
        rows = rows[: args.max_candidates]
    return rows


def call_deepseek(client, args, system, user):
    last_error = None
    for retry_id in range(3):
        try:
            resp = client.chat.completions.create(
                model=args.api_model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                stream=False,
                extra_body={"thinking": {"type": "disabled"}},
            )
            return resp.choices[0].message.content or "", None
        except Exception as exc:
            last_error = repr(exc)
            if retry_id < 2:
                time.sleep(2 + retry_id)
    return "", last_error


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    args = parse_args()
    random.seed(args.seed)
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is not set.")

    out_dir = Path(args.output_dir)
    reports_dir = Path(args.reports_dir)
    dataset_output_dir = Path(args.dataset_output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    bank = json.loads(Path(args.amr_bank_path).read_text(encoding="utf-8"))
    metadata = json.loads(Path(args.amr_bank_metadata_path).read_text(encoding="utf-8"))
    candidates = load_candidates(args)
    if len(candidates) < args.target_accepted:
        print(f"WARNING: only {len(candidates)} unique candidate prompts available for target {args.target_accepted}", file=sys.stderr)

    client = OpenAI(api_key=api_key, base_url=args.api_base_url)
    accepted_records = []
    rejected_records = []
    all_records = []

    progress = tqdm(candidates, desc="DeepSeek accepted SFT500", total=len(candidates))
    for candidate_id, cand in enumerate(progress):
        if len(accepted_records) >= args.target_accepted:
            break
        template_index = len(accepted_records) % len(bank)
        target_template = bank[template_index]["normalized_template_amr"]
        system = build_system_prompt(target_template, metadata, args.style_mode)
        user = f"Solve this grade-school math problem step by step.\n\nQuestion: {cand['question']}"
        raw_output, api_error = call_deepseek(client, args, system, user)
        full_answer = clean_text(raw_output)
        final_sentence = extract_last_sentence(raw_output)
        record = {
            "accepted_id": None,
            "candidate_id": candidate_id,
            "source": cand["source"],
            "source_index": cand["source_index"],
            "question_id": stable_id(cand["prompt"]),
            "prompt": cand["prompt"],
            "question": cand["question"],
            "template_index": template_index,
            "chosen_template": target_template,
            "raw_output": raw_output,
            "full_answer": full_answer,
            "final_sentence": final_sentence,
            "accepted": False,
            "fallback": True,
            "s2match_score": None,
            "best_score": None,
            "raw_amr": "",
            "standard_template_amr": "",
            "fingerprint_template_amr": "",
            "error": api_error,
            "api_model": args.api_model,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "threshold": args.threshold,
            "amr_bank_path": args.amr_bank_path,
            "generation_backend": "deepseek_api",
            "prompt_location": "system",
            "style_mode": args.style_mode,
        }
        if not api_error:
            try:
                raw_amr, standard, fingerprint = sentence_to_fingerprint(final_sentence)
                accepted, score = decide_s2match_match(fingerprint, target_template, threshold=args.threshold)
                record.update({
                    "accepted": bool(accepted),
                    "fallback": not bool(accepted),
                    "s2match_score": score,
                    "best_score": score,
                    "raw_amr": raw_amr,
                    "standard_template_amr": standard,
                    "fingerprint_template_amr": fingerprint,
                    "error": None,
                })
            except Exception as exc:
                record["error"] = repr(exc)

        if record["accepted"]:
            record["accepted_id"] = len(accepted_records)
            accepted_records.append(record)
        else:
            rejected_records.append(record)
        all_records.append(record)

        if len(all_records) % 25 == 0 or record["accepted"]:
            write_jsonl(out_dir / "accepted_metadata.jsonl", accepted_records)
            write_jsonl(out_dir / "rejected_metadata.jsonl", rejected_records)
            write_jsonl(out_dir / "all_attempt_metadata.jsonl", all_records)
            teacher_rows = [{"prompt_id": r["accepted_id"], "question": r["question"], "prompt": r["prompt"], "response": r["full_answer"], "text": r["full_answer"]} for r in accepted_records]
            write_jsonl(out_dir / "teacher_outputs.jsonl", teacher_rows)
        progress.set_postfix({"accepted": len(accepted_records), "rejected": len(rejected_records)})
        if args.sleep_seconds:
            time.sleep(args.sleep_seconds)

    scores = [r["s2match_score"] for r in accepted_records if isinstance(r.get("s2match_score"), (int, float))]
    attempts_scores = [r["s2match_score"] for r in all_records if isinstance(r.get("s2match_score"), (int, float))]
    summary = {
        "target_accepted": args.target_accepted,
        "accepted": len(accepted_records),
        "rejected": len(rejected_records),
        "attempted": len(all_records),
        "candidate_pool_size": len(candidates),
        "accepted_rate_over_attempts": len(accepted_records) / len(all_records) if all_records else None,
        "avg_accepted_score": statistics.mean(scores) if scores else None,
        "min_accepted_score": min(scores) if scores else None,
        "max_accepted_score": max(scores) if scores else None,
        "avg_attempt_score": statistics.mean(attempts_scores) if attempts_scores else None,
        "max_attempt_score": max(attempts_scores) if attempts_scores else None,
        "amr_bank_path": args.amr_bank_path,
        "amr_bank_metadata_path": args.amr_bank_metadata_path,
        "output_dir": str(out_dir),
        "dataset_output_dir": str(dataset_output_dir),
        "reports_dir": str(reports_dir),
        "candidate_data": args.candidate_data,
        "try_hf_gsm8k": args.try_hf_gsm8k,
        "api_model": args.api_model,
        "threshold": args.threshold,
        "style_mode": args.style_mode,
    }

    write_jsonl(out_dir / "accepted_metadata.jsonl", accepted_records)
    write_jsonl(out_dir / "rejected_metadata.jsonl", rejected_records)
    write_jsonl(out_dir / "all_attempt_metadata.jsonl", all_records)
    write_jsonl(out_dir / "teacher_outputs.jsonl", [{"prompt_id": r["accepted_id"], "question": r["question"], "prompt": r["prompt"], "response": r["full_answer"], "text": r["full_answer"]} for r in accepted_records])
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    exclusion_rows = [{
        "accepted_id": r["accepted_id"],
        "question_id": r["question_id"],
        "source": r["source"],
        "source_index": r["source_index"],
        "question": r["question"],
        "prompt": r["prompt"],
    } for r in accepted_records]
    write_jsonl(reports_dir / "exclusion_questions.jsonl", exclusion_rows)
    (reports_dir / "exclusion_manifest.json").write_text(json.dumps({
        "count": len(exclusion_rows),
        "question_ids": [r["question_id"] for r in exclusion_rows],
        "source_note": "Exclude these GSM8K questions from downstream train/test evaluation splits.",
        "summary": summary,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if accepted_records:
        dataset_rows = [{
            "id": r["accepted_id"],
            "question_id": r["question_id"],
            "source": r["source"],
            "source_index": r["source_index"],
            "prompt": r["prompt"],
            "question": r["question"],
            "response": r["full_answer"],
            "final_sentence": r["final_sentence"],
            "template_index": r["template_index"],
            "s2match_score": r["s2match_score"],
            "fingerprint_template_amr": r["fingerprint_template_amr"],
            "chosen_template": r["chosen_template"],
        } for r in accepted_records]
        ds = Dataset.from_list(dataset_rows)
        if dataset_output_dir.exists():
            import shutil
            shutil.rmtree(dataset_output_dir)
        ds.save_to_disk(str(dataset_output_dir))

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if len(accepted_records) < args.target_accepted:
        raise SystemExit(f"Only accepted {len(accepted_records)} / {args.target_accepted}; add more candidate data and rerun.")


if __name__ == "__main__":
    main()
