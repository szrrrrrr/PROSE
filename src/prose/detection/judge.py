"""AMR-aware LLM audit for final-sentence PROSE fingerprints.

This is an auxiliary audit layer. It does not replace the strict AMR parser +
S2Match detector. It asks an LLM to judge whether candidate final sentences are
compatible with the provided abstract AMR templates after PROSE abstraction.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import requests


SENTENCE_RE = re.compile(r"(?s)([^.!?。！？]+[.!?。！？])\s*$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["single"], required=True)
    parser.add_argument("--bank-metadata", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--eval-jsonl")
    parser.add_argument("--api-model", default="deepseek-v4-flash")
    parser.add_argument("--api-base-url", default="https://api.deepseek.com")
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--sleep-seconds", type=float, default=0.05)
    parser.add_argument("--dataset-label", default="")
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def extract_final_sentence(row: dict[str, Any]) -> str:
    if row.get("final_sentence"):
        return str(row["final_sentence"]).strip()
    text = row.get("raw_output") or row.get("full_answer") or row.get("response") or row.get("text") or ""
    text = str(text).strip()
    if not text:
        return ""
    match = SENTENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    return text.splitlines()[-1].strip()


def template_examples(template: dict[str, Any], max_examples: int = 10) -> list[str]:
    examples = []
    for example in template.get("diverse_examples", [])[:max_examples]:
        sentence = example.get("slot_sentence") or example.get("sentence") or example.get("source_sentence")
        if sentence and sentence not in examples:
            examples.append(sentence)
    return examples


def build_bank_templates(path: Path) -> list[dict[str, Any]]:
    meta = json.loads(path.read_text(encoding="utf-8"))
    templates = []
    for template in meta["templates"]:
        templates.append(
            {
                "template_id": template["template_id"],
                "canonical_sentence": template.get("slot_sentence") or template.get("source_sentence"),
                "template_amr": template["fingerprint_template_amr"],
                "meaning_pattern": template.get("meaning_pattern", ""),
                "accepted_examples": template_examples(template),
            }
        )
    return templates


def system_prompt() -> str:
    return (
        "You are a careful AMR fingerprint auditor.\n\n"
        "AMR (Abstract Meaning Representation) is a graph-based representation of a sentence's meaning.\n"
        "Each node is a concept and each edge represents a semantic role or relationship.\n\n"
        "Your job is to judge whether a candidate final sentence naturally aligns with one of the provided abstract AMR fingerprint structures.\n\n"
        "You must judge AMR-level structural compatibility, not surface wording, not answer correctness, and not whether the math or medical answer is correct.\n\n"
        "Return valid JSON only."
    )


def build_user_payload(bank_templates: list[dict[str, Any]], candidates: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "task": "Judge whether each candidate final sentence matches one of the PROSE AMR fingerprint templates at the abstract AMR-structure level.",
        "amr_rules": [
            "AMR is a graph-based meaning representation.",
            "Each node is a concept.",
            "Edges such as :ARG0, :ARG1, :ARG2, :mod, :time, :op1 represent semantic roles or relationships.",
            ":ARG0 is often the source, agent, or causing action.",
            ":ARG1 is often the main object, result, affected thing, or outcome.",
            ":ARG2 is often a value, endpoint, or secondary argument.",
            ":mod represents a modifier.",
            ":time represents a temporal or ordering relation.",
            ":op1 represents an item inside a compound/list-like structure.",
        ],
        "abstraction_rules": [
            "V means an abstract verb/action/event concept.",
            "N means an abstract noun/entity concept.",
            "ADJ means an abstract adjective/modifier concept.",
            "NE means a named entity-like answer slot when present.",
            "NUM means a numeric value.",
            "STR means a string-like constant.",
            "Variable names such as x0, x1, a, b do not matter.",
            "Concrete numbers are normalized to NUM.",
            "Concrete nouns, verbs, and adjectives are abstracted to V, N, ADJ when appropriate.",
            "The candidate sentence should not literally contain V, N, ADJ, NUM, STR, AMR, template, or fingerprint.",
        ],
        "judging_rules": [
            "Only judge the candidate final sentence.",
            "Do not judge whether the numeric, legal, or medical answer is correct.",
            "Judge whether the candidate sentence naturally aligns with one of the target AMR structures.",
            "Mark YES only if its likely abstract AMR preserves the main predicate-argument structure of one target template.",
            "Mark NO if it only has a vaguely similar meaning but does not preserve the AMR-level structure.",
            "Mark UNCERTAIN if it might match semantically but the AMR structure is unclear.",
            "Use the Template AMR, the meaning pattern if present, and the accepted examples together.",
        ],
        "target_amr_fingerprint_templates": bank_templates,
        "candidates": candidates,
        "output_schema": {
            "items": [
                {
                    "item_id": "int",
                    "amr_structural_match": "yes/no/uncertain",
                    "matched_template_id": "template_id or null",
                    "confidence": "high/medium/low",
                    "reason": "Explain using AMR-level structure, e.g. ARG0 source/action, ARG1 outcome, ARG2 slot/NUM, modifier, or time relation.",
                    "surface_only_match": "true/false",
                }
            ],
            "summary": {"yes": "int", "no": "int", "uncertain": "int"},
        },
    }


def parse_json_content(content: str) -> Any:
    text = (content or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    candidates = []
    for left, right in [("[", "]"), ("{", "}")]:
        start = text.find(left)
        end = text.rfind(right)
        if start != -1 and end != -1 and end > start:
            candidates.append(text[start : end + 1])
    last_error = None
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except Exception as exc:
            last_error = exc
    raise last_error or ValueError("No JSON content found")


def call_deepseek(args: argparse.Namespace, bank_templates: list[dict[str, Any]], batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is not set.")
    url = args.api_base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    body = {
        "model": args.api_model,
        "messages": [
            {"role": "system", "content": system_prompt()},
            {"role": "user", "content": json.dumps(build_user_payload(bank_templates, batch), ensure_ascii=False)},
        ],
        "temperature": 0,
        "top_p": 1,
        "max_tokens": 4096,
        "response_format": {"type": "json_object"},
    }
    last_error = None
    for attempt in range(args.max_retries):
        try:
            response = requests.post(url, headers=headers, json=body, timeout=args.timeout)
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            data = parse_json_content(content)
            if isinstance(data, list):
                return data
            return data.get("items", [])
        except Exception as exc:
            last_error = repr(exc)
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(last_error or "DeepSeek judge failed.")


def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
    yes = sum(1 for item in items if str(item.get("amr_structural_match", "")).lower() == "yes")
    no = sum(1 for item in items if str(item.get("amr_structural_match", "")).lower() == "no")
    uncertain = sum(1 for item in items if str(item.get("amr_structural_match", "")).lower() == "uncertain")
    return {"total": len(items), "yes": yes, "no": no, "uncertain": uncertain, "match_rate": yes / len(items) if items else None}


def judge_jsonl(
    args: argparse.Namespace,
    bank_templates: list[dict[str, Any]],
    jsonl_path: Path,
    output_path: Path,
    dataset_label: str,
) -> dict[str, Any]:
    if output_path.exists():
        try:
            data = json.loads(output_path.read_text(encoding="utf-8"))
            if data.get("summary"):
                return data["summary"]
        except Exception:
            pass

    rows = load_jsonl(jsonl_path)
    candidates = []
    skipped_strict_yes = 0
    skipped_assumed_no = 0
    for index, row in enumerate(rows, 1):
        strict_yes = row.get("accepted") is True
        score = row.get("s2match_score", row.get("best_score"))
        candidates.append(
            {
                "item_id": index,
                "final_sentence": extract_final_sentence(row),
                "strict_detector_accepted": strict_yes,
                "strict_detector_score": score,
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    batch_dir = output_path.with_suffix("")
    batch_dir.mkdir(parents=True, exist_ok=True)
    judged = []
    for batch_index, start in enumerate(range(0, len(candidates), args.batch_size), 1):
        batch_path = batch_dir / f"batch_{batch_index:04d}.json"
        if batch_path.exists():
            batch_data = json.loads(batch_path.read_text(encoding="utf-8"))
            batch_items = batch_data["items"]
        else:
            batch_items = call_deepseek(args, bank_templates, candidates[start : start + args.batch_size])
            batch_path.write_text(json.dumps({"items": batch_items}, ensure_ascii=False, indent=2), encoding="utf-8")
            if args.sleep_seconds:
                time.sleep(args.sleep_seconds)
        judged.extend(batch_items)

    by_id = {int(item["item_id"]): item for item in judged if "item_id" in item}
    merged = []
    for candidate in candidates:
        merged.append({**candidate, **by_id.get(candidate["item_id"], {})})

    summary = summarize(merged)
    summary["source_total"] = len(rows)
    summary["skipped_strict_yes"] = skipped_strict_yes
    summary["skipped_assumed_no"] = skipped_assumed_no
    summary["audited_match"] = skipped_strict_yes + summary["yes"]
    summary["audited_total"] = len(rows)
    summary["audited_match_rate"] = summary["audited_match"] / len(rows) if rows else None
    summary["dataset_label"] = dataset_label
    output = {"summary": summary, "items": merged, "source_path": str(jsonl_path)}
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def run_single(args: argparse.Namespace, bank_templates: list[dict[str, Any]]) -> None:
    if not args.eval_jsonl:
        raise RuntimeError("--eval-jsonl is required for --mode single")
    out_dir = Path(args.output_dir)
    summary = judge_jsonl(args, bank_templates, Path(args.eval_jsonl), out_dir / "amr_aware_judge.json", args.dataset_label)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    args = parse_args()
    bank_templates = build_bank_templates(Path(args.bank_metadata))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "amr_aware_prompt_context.json").write_text(
        json.dumps({"system_prompt": system_prompt(), "bank_templates": bank_templates}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    run_single(args, bank_templates)


if __name__ == "__main__":
    main()
