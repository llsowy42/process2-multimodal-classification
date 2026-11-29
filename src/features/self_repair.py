"""CTD 전사문의 로컬 LLM 기반 자기수정 특징 추출.

- 자기수정 횟수 및 단어 수 대비 비율 산출
"""

import argparse
from pathlib import Path

import pandas as pd

from llm_local import generate_json

SYSTEM_PROMPT = """You are a clinical linguist analyzing a transcript of a picture description task \
(Cookie Theft) produced by an older adult being assessed for cognitive decline.

Your job is to find instances of SELF-REPAIR (self-correction) by the SPEAKER only: moments where \
the speaker starts to say something, then stops and corrects it. Classify each instance you find \
into exactly one of these types:
- "word_substitution": one word/phrase is replaced by another ("the boy... the girl is climbing")
- "restart": speaker cuts off and restarts the phrase ("he's rea- he's reaching for the cookie")
- "explicit_correction": an explicit correction marker is used ("sorry, I mean...", "no wait, ...")

Do NOT count:
- simple disfluencies with no correction (just "um", "uh")
- repetition of the same word for emphasis, not correction

Respond with ONLY a JSON object, no other text, in this exact format. Do NOT quote or repeat any \
words from the transcript — list only the type labels:
{"self_repairs": ["<type>", "<type>", ...], "count": <integer>}

A typical transcript has fewer than 10 self-repairs. Do NOT repeat the same label more than twice \
in a row, and never list more than 20 items — if you notice yourself repeating, stop and close the \
JSON object immediately with your count so far.

Example:
Transcript: "the mother is washing the- drying the dishes while um the sink is is overflowing"
Output: {"self_repairs": ["restart"], "count": 1}
"""

USER_PROMPT_TEMPLATE = (
    "Transcript:\n\"{transcript}\"\n\n"
    "Find all self-repairs and respond with the JSON object only."
)

VALID_REPAIR_TYPES = {"word_substitution", "restart", "explicit_correction"}


def extract_repair_count(result: dict):
    """허용 라벨 검증 및 자기수정 목록의 길이 반환.

    - 스키마 불일치 시 None 반환
    """
    repairs = result.get("self_repairs")
    if not isinstance(repairs, list):
        return None
    if not all(isinstance(r, str) and r in VALID_REPAIR_TYPES for r in repairs):
        return None
    return len(repairs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/processed/manifest.parquet")
    parser.add_argument("--task", default="CTD")
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--fp16-only", action="store_true",
                         help="4bit 양자화 안 쓰고 bf16만 사용 (bitsandbytes 문제 시)")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--cache-dir", default="outputs/features/.cache/self_repair")
    parser.add_argument("--overwrite-cache", action="store_true")
    parser.add_argument("--output", default="outputs/features/self_repair_features.parquet")
    args = parser.parse_args()

    manifest = pd.read_parquet(args.manifest)
    subset = manifest[manifest["task"] == args.task]
    if subset.empty:
        raise ValueError(f"manifest에 task=={args.task}인 행이 없습니다")

    cache_dir = Path(args.cache_dir)
    rows = []
    failed = []
    for _, row in subset.iterrows():
        transcript = row["transcript"] or ""
        n_words = len(transcript.split())
        result = generate_json(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=USER_PROMPT_TEMPLATE.format(transcript=transcript),
            model_name=args.model,
            max_new_tokens=args.max_new_tokens,
            load_in_4bit=not args.fp16_only,
            cache_dir=cache_dir,
            subject_id=row["subject_id"],
            task=args.task,
            prompt_version="v2",
            overwrite_cache=args.overwrite_cache,
            # 9토큰 단위 반복 생성 억제
            no_repeat_ngram_size=9,
            cache_allowed_keys={"self_repairs"},
            validate=lambda response: extract_repair_count(response) is not None,
        )
        if result is None:
            # 무효 응답의 결측 처리
            rows.append({
                "subject_id": row["subject_id"],
                "self_repair_count": float("nan"),
                "self_repair_rate": float("nan"),
            })
            failed.append(row["subject_id"])
            print(f"[self_repair] {row['subject_id']} 처리 실패 (LLM 응답 실패 -> NaN)")
            continue

        count = extract_repair_count(result)
        rows.append({
            "subject_id": row["subject_id"],
            "self_repair_count": count,
            "self_repair_rate": (count / n_words) if n_words > 0 else float("nan"),
        })
        print(f"[self_repair] {row['subject_id']} 처리 완료 (count={count})")

    df = pd.DataFrame(rows)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"저장 완료: {out_path} ({df.shape[0]} rows, {df.shape[1]} cols)")
    if failed:
        print(f"[warn] LLM 응답 실패로 NaN 처리된 subject {len(failed)}명: {failed}")


if __name__ == "__main__":
    main()
