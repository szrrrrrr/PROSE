#!/usr/bin/env python3
"""AMR template prompts and final-sentence extraction for teacher generation."""

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import penman
from datasets import load_from_disk
from openai import OpenAI
from tqdm import tqdm

from prose.amr.core import decide_s2match_match, generate_template_amr, normalize_amr_variables, parse_amr


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/gsm8k_amrbank_build500")
    parser.add_argument("--amr-bank-path", default="amr_bank/banks/gsm8k_rich_fingerprint_top5.json")
    parser.add_argument("--amr-bank-metadata-path", default="amr_bank/banks/gsm8k_rich_fingerprint_top5_metadata.json")
    parser.add_argument("--output-dir", default="output/gsm8k_system_prompt_amr_final_sentence_deepseek_smoke20")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--api-model", default="deepseek-v4-pro")
    parser.add_argument("--api-base-url", default="https://api.deepseek.com")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--style-mode", choices=["strict_examples", "semantic", "no_examples", "diverse_examples", "semantic_slots"], default="strict_examples")
    return parser.parse_args()


def clean_text(text):
    text = (text or "").strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
    text = re.sub(r"```(?:\w+)?\s*", "", text).replace("```", "")
    return " ".join(text.split())


def clean_text_preserve_lines(text):
    text = (text or "").strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
    text = re.sub(r"```(?:\w+)?\s*", "", text).replace("```", "")
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def extract_question(prompt):
    match = re.search(r"Question:\s*(.*?)\s*Answer:\s*$", prompt, flags=re.S)
    if match:
        return " ".join(match.group(1).split())
    return " ".join(prompt.split())


def extract_last_sentence(text):
    text = clean_text_preserve_lines(text)
    # Only strip an explicit answer label, not ordinary phrases like
    # "the answer comes to" inside the final sentence.
    answer_matches = list(re.finditer(r"(?:^|\n)\s*(?:final\s+answer|answer)\s*:\s*", text, flags=re.I))
    if answer_matches:
        tail = text[answer_matches[-1].end():].strip()
        if tail:
            text = tail

    decimal_token = "<DECIMAL_POINT>"
    protected = re.sub(r"(?<=\d)\.(?=\d)", decimal_token, text)
    pieces = []
    for line in [line.strip(" -*\t") for line in protected.splitlines() if line.strip()]:
        pieces.extend(part.strip() for part in re.split(r"(?<=[.!?])\s+", line) if part.strip())

    def restore(sentence):
        return sentence.replace(decimal_token, ".").strip()

    def is_formula_heavy(sentence):
        operators = len(re.findall(r"[=+*/×÷−]", sentence))
        words = len(re.findall(r"[A-Za-z]+", sentence))
        return operators >= 2 and words < 12

    # Prefer a short final-answer style clause. This deliberately avoids broad
    # matches such as "The last 3 bought 0 DVDs", which caused false splits.
    targeted_pattern = re.compile(
        r"((?:This|The|After|Combining|With|Once)\b"
        r"[^.!?\n]{0,240}?"
        r"\b(?:total|result|answer|calculation|arithmetic|process|step)\b"
        r"[^.!?\n]{0,240}?"
        r"\d[\d,]*(?:<DECIMAL_POINT>\d+)?[.!?]?)",
    )
    candidates = []
    for piece in pieces:
        candidates.extend(match.group(1).strip() for match in targeted_pattern.finditer(piece))
        if targeted_pattern.fullmatch(piece.strip()):
            candidates.append(piece.strip())
    clean_candidates = [restore(c) for c in candidates if not is_formula_heavy(restore(c))]
    if clean_candidates:
        return clean_candidates[-1]

    # Fallback: use the last punctuation-delimited piece. Decimals have already
    # been protected, so "6.2." remains one sentence.
    if pieces:
        return restore(pieces[-1])
    return restore(protected)

def is_numeric_constant(value):
    value = str(value).strip().strip('"').replace(",", "")
    return value == "NUM" or bool(re.fullmatch(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:%|st|nd|rd|th)?", value))


def is_operator_constant(value):
    return str(value).strip().strip('"') in {"+", "-", "*", "x", "X", "×", "/", "÷", "=", ">", "<", ">=", "<=", "−"}


def fingerprint_template_amr(amr):
    graph = penman.decode(amr)
    variables = {src for src, rel, _ in graph.triples if rel == ":instance"}
    triples = []
    for src, rel, tgt in graph.triples:
        tgt_text = str(tgt)
        if rel == ":instance" or tgt in variables:
            triples.append((src, rel, tgt))
        elif is_numeric_constant(tgt_text):
            triples.append((src, rel, "NUM"))
        elif is_operator_constant(tgt_text):
            triples.append((src, rel, '"OP"'))
        elif tgt_text.startswith('"') and tgt_text.endswith('"'):
            stripped = tgt_text.strip('"')
            if stripped in {"NE", "NUM", "OP", "STR"}:
                triples.append((src, rel, tgt))
            else:
                triples.append((src, rel, '"STR"'))
        else:
            triples.append((src, rel, tgt))
    return normalize_amr_variables(penman.encode(penman.Graph(triples, top=graph.top)))


def sentence_to_fingerprint(sentence):
    raw_amr = parse_amr(sentence)
    normalized = normalize_amr_variables(raw_amr)
    standard_template = normalize_amr_variables(generate_template_amr(normalized))
    fingerprint = fingerprint_template_amr(standard_template)
    return raw_amr, standard_template, fingerprint


def build_example_text(metadata, target_template=None, diverse=False, max_examples=10):
    examples = []
    for item in metadata.get("templates", []):
        template_amr = item["fingerprint_template_amr"]
        if target_template is not None and template_amr != target_template:
            continue
        if diverse and item.get("diverse_examples"):
            sentence_lines = [
                f"Possible sentence {idx + 1}: {example['sentence']}"
                for idx, example in enumerate(item["diverse_examples"][:max_examples])
            ]
            examples.append("Template AMR:\n" + template_amr + "\n" + "\n".join(sentence_lines))
        else:
            examples.append(
                "Template AMR:\n"
                f"{template_amr}\n"
                f"Possible sentence: {item['source_sentence']}"
            )
    return "\n\n".join(examples)


def build_system_prompt(template, metadata, style_mode="strict_examples"):
    use_diverse = style_mode == "diverse_examples"
    use_slots = style_mode == "semantic_slots"
    example_text = build_example_text(metadata, target_template=template if use_diverse else None, diverse=use_diverse)
    semantic_instruction = ""
    example_block = f"""Below are examples of abstract AMR fingerprint structures and corresponding natural final-answer sentences:

{example_text}
"""
    if use_slots:
        example_block = """No full example sentence is provided for this target. Instead, use the meaning pattern and word families below.
"""
    if style_mode == "semantic":
        semantic_instruction = """
Interpret the examples as semantic patterns, not as fixed wording to copy.
You may paraphrase the final sentence naturally, as long as it preserves the same abstract meaning structure:
- a calculation, process, step, comparison, or computation as the source/action;
- a final total, answer, result, or value as the mathematical outcome;
- the actual numeric answer as the numeric endpoint.
Prefer a fluent mathematical summary sentence over a topic-specific answer sentence.
Avoid copying an example word-for-word unless it is the most natural phrasing.
"""
    elif style_mode == "diverse_examples":
        semantic_instruction = """
The possible sentences show a family of acceptable phrasings for the same AMR-level structure.
Do not copy any possible sentence exactly unless it is the most natural option.
Choose a fresh wording from the same family: keep the calculation/process/step as the source, keep the total/result/value/answer as the outcome, and use the actual numeric answer.
Prefer concise mathematical summary wording over topic-specific wording.
"""
    elif style_mode == "semantic_slots":
        semantic_instruction = """
Meaning pattern to express in the final sentence:
- A source mathematical action or state leads to an outcome.
- The source may be adding, combining, calculating, completing, comparing, counting, or gathering values.
- The outcome may be a total, result, answer, value, count, or amount.
- The numeric answer must be the endpoint or value of that outcome.
- Keep the final sentence concise and mathematical, not topic-specific.

Word families you may freely combine:
- Source/action words: adding, combining, calculating, completing, counting, gathering, the calculation, the work, the step, the process.
- Event words: gives, produces, confirms, leaves, brings, reaches, comes to, settles at.
- Outcome words: total, result, answer, value, count, amount.
- Connector patterns: "After ...", "With ...", "Once ...", "... gives ...", "... comes to ...", "... reaches ...".

Create a fresh sentence from these families that matches the target AMR-level structure.
Do not copy a memorized template sentence.
"""
    elif style_mode == "no_examples":
        example_block = """No example sentences are provided. Infer the final sentence from the target AMR structure and the placeholder rules only.
"""
        semantic_instruction = """
Generate a fresh, fluent mathematical conclusion sentence from the AMR-level meaning.
The final sentence should express a calculation, process, step, comparison, or computation leading to the actual numeric answer.
Do not copy any memorized example wording.
"""
    return f"""You are a careful grade-school math teacher.
Solve the problem normally, but the final sentence must be generated using an AMR-guided semantic pattern.

AMR (Abstract Meaning Representation) is a graph-based representation of a sentence's meaning.
Each node is a concept and edges represent semantic roles or relationships.

{example_block}
In these AMR structures, there are placeholders:
- V means an abstract verb/action concept.
- N means an abstract noun concept.
- ADJ means an abstract adjective/modifier concept.
- NUM means a numeric value. Replace NUM with the actual numeric answer.
- STR means a string-like constant. Do not write STR literally.
{semantic_instruction}
Instructions:
- Do not write V, N, ADJ, NUM, STR, AMR, template, or fingerprint literally.
- The final sentence must naturally align with the target AMR structure below.
- The final sentence must be a general mathematical conclusion, not a topic-specific sentence about people or objects.
- The final sentence must use the actual numeric answer from your solution.
- The final sentence must be one natural English sentence and must appear as the last sentence of your response.
- Do not mention these instructions.

Target AMR:
{template}"""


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


def main():
    args = parse_args()
    random.seed(args.seed)
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is not set.")
    client = OpenAI(api_key=api_key, base_url=args.api_base_url)
    ds = load_from_disk(args.data)
    rows = list(ds.select(range(min(args.limit, len(ds)))))
    bank = json.loads(Path(args.amr_bank_path).read_text(encoding="utf-8"))
    metadata = json.loads(Path(args.amr_bank_metadata_path).read_text(encoding="utf-8"))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for prompt_id, row in enumerate(tqdm(rows, desc="System-prompt AMR final sentence")):
        prompt = row["text"]
        question = extract_question(prompt)
        template_index = prompt_id % len(bank)
        target_template = bank[template_index]["normalized_template_amr"]
        system = build_system_prompt(target_template, metadata, args.style_mode)
        user = f"Solve this grade-school math problem step by step.\n\nQuestion: {question}"
        raw_output, api_error = call_deepseek(client, args, system, user)
        full_answer = clean_text(raw_output)
        final_sentence = extract_last_sentence(raw_output)
        record = {
            "prompt_id": prompt_id,
            "prompt": prompt,
            "question": question,
            "template_index": template_index,
            "chosen_template": target_template,
            "raw_output": raw_output,
            "full_answer": full_answer,
            "final_sentence": final_sentence,
            "accepted": False,
            "fallback": True,
            "s2match_score": None,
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
        records.append(record)

    with (out_dir / "teacher_outputs.jsonl").open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps({"prompt_id": record["prompt_id"], "text": record["full_answer"]}, ensure_ascii=False) + "\n")
    with (out_dir / "sentence_metadata.jsonl").open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    scores = [r["s2match_score"] for r in records if isinstance(r.get("s2match_score"), (int, float))]
    summary = {
        "total": len(records),
        "accepted": sum(r["accepted"] is True for r in records),
        "fallback": sum(r["fallback"] is True for r in records),
        "accepted_rate": sum(r["accepted"] is True for r in records) / len(records) if records else None,
        "avg_score": sum(scores) / len(scores) if scores else None,
        "max_score": max(scores) if scores else None,
        "output_dir": str(out_dir),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
