"""CTD 전사문의 로컬 LLM 기반 개념별 명명 방식 분류.

- 직접 명명·우회 표현·기술적 표현의 횟수 및 우회 표현 비율 산출
"""

import argparse
from pathlib import Path

import pandas as pd

from information_units import INFORMATION_UNITS
from llm_local import generate_json

# 활용형 중복 제거 및 개념 대표형 선택
_DUPLICATE_FORMS = {"fall", "reach", "take", "steal", "wash", "dry", "overflow", "laugh"}
CORE_UNITS = sorted(u for u in INFORMATION_UNITS if u not in _DUPLICATE_FORMS)
VALID_STATUSES = {"direct", "circumlocution", "descriptive", "absent"}


def extract_statuses(items):
    """필수 개념의 정확히 1회 포함 여부 및 상태 라벨 검증.

    - 유효 상태 목록 또는 None 반환
    """
    if not isinstance(items, list) or not all(isinstance(it, dict) for it in items):
        return None
    units_seen = [it.get("unit") for it in items]
    statuses = [it.get("status") for it in items]
    if not all(isinstance(u, str) for u in units_seen):
        return None
    if not all(isinstance(s, str) for s in statuses):
        return None
    schema_ok = (
        len(units_seen) == len(CORE_UNITS)
        and set(units_seen) == set(CORE_UNITS)
        and all(s in VALID_STATUSES for s in statuses)
    )
    return statuses if schema_ok else None


def select_cache_fields(response: dict) -> dict:
    """검증된 개념별 unit·status 추출."""
    return {"items": [{"unit": item["unit"], "status": item["status"]} for item in response["items"]]}


SYSTEM_PROMPT = """You are a clinical linguist analyzing a transcript of the Cookie Theft picture \
description task, used to assess cognitive decline in older adults.

You are given a list of standard concepts that typically appear in descriptions of this picture. \
For EACH concept, decide whether the speaker:
- "direct": named it directly or with an obvious synonym (e.g., "kid" for "boy", "container" for "jar")
- "circumlocution": referred to it WITHOUT naming it, by describing its appearance, function, or \
  location instead, AND showed clear signs of word-finding difficulty while doing so — e.g. a \
  hesitation marker ("um", "uh") right before/during the description, a false start or \
  self-correction, or an explicit comment like "I don't know what it's called" or "whatever you \
  call it". This label means a WORD-FINDING FAILURE, not just a stylistic choice.
- "descriptive": referred to it WITHOUT naming it, but FLUENTLY and with no signs of struggle — a \
  natural, confident way of describing the scene without using the exact target word. This is NOT \
  a sign of cognitive impairment, just a narrative choice. This is the DEFAULT when a concept is \
  referenced but not named — only use "circumlocution" if struggle signs are clearly present.
- "absent": not mentioned at all

The distinction between "circumlocution" and "descriptive" is critical and easy to get wrong: most \
indirect references in free-form picture descriptions are just "descriptive", NOT "circumlocution". \
Only label something "circumlocution" if there is concrete evidence in the wording itself (hesitation, \
self-correction, explicit "don't know the word" comment) that the speaker was struggling.

Respond with ONLY a JSON object, no other text, in this exact format:
{"items": [{"unit": "<concept>", "status": "direct"|"circumlocution"|"descriptive"|"absent"}]}
Include every concept from the list exactly once.

Examples:
Transcript: "the boy is climbing up on the, um, the thing he stands on, to reach the jar"
-> for concept "stool": status="circumlocution" (hesitation "um" right at the word-search point)

Transcript: "the boy is standing on a little step to reach the jar"
-> for concept "stool": status="descriptive" (fluent, confident, no struggle signs — just a
   different way of describing it)
"""

USER_PROMPT_TEMPLATE = (
    "Concepts to check: {units}\n\n"
    "Transcript:\n\"{transcript}\"\n\n"
    "Classify every concept and respond with the JSON object only."
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/processed/manifest.parquet")
    parser.add_argument("--task", default="CTD")
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--fp16-only", action="store_true",
                         help="4bit 양자화 안 쓰고 bf16만 사용 (bitsandbytes 문제 시)")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--cache-dir", default="outputs/features/.cache/circumlocution")
    parser.add_argument("--overwrite-cache", action="store_true")
    parser.add_argument("--debug", action="store_true",
                        help="생성 토큰 수 및 종료 사유 출력")
    parser.add_argument("--output", default="outputs/features/circumlocution_features.parquet")
    args = parser.parse_args()

    manifest = pd.read_parquet(args.manifest)
    subset = manifest[manifest["task"] == args.task]
    if subset.empty:
        raise ValueError(f"manifest에 task=={args.task}인 행이 없습니다")

    units_str = ", ".join(CORE_UNITS)
    cache_dir = Path(args.cache_dir)
    rows = []
    failed = []
    for _, row in subset.iterrows():
        transcript = row["transcript"] or ""
        result = generate_json(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=USER_PROMPT_TEMPLATE.format(units=units_str, transcript=transcript),
            model_name=args.model,
            max_new_tokens=args.max_new_tokens,
            load_in_4bit=not args.fp16_only,
            cache_dir=cache_dir,
            subject_id=row["subject_id"],
            task=args.task,
            prompt_version="v2",
            overwrite_cache=args.overwrite_cache,
            debug=args.debug,
            cache_allowed_keys={"items"},
            validate=lambda response: extract_statuses(response.get("items")) is not None,
            sanitize=select_cache_fields,
        )
        if result is None:
            # 무효 응답의 결측 처리
            rows.append({
                "subject_id": row["subject_id"],
                "circumlocution_count": float("nan"),
                "direct_naming_count": float("nan"),
                "descriptive_count": float("nan"),
                "circumlocution_rate": float("nan"),
            })
            failed.append(row["subject_id"])
            print(f"[circumlocution] {row['subject_id']} 처리 실패 (LLM 응답 실패 -> NaN)")
            continue

        statuses = extract_statuses(result["items"])

        n_circum = sum(1 for s in statuses if s == "circumlocution")
        n_direct = sum(1 for s in statuses if s == "direct")
        n_descriptive = sum(1 for s in statuses if s == "descriptive")
        denom = n_circum + n_direct + n_descriptive
        rows.append({
            "subject_id": row["subject_id"],
            "circumlocution_count": n_circum,
            "direct_naming_count": n_direct,
            "descriptive_count": n_descriptive,
            "circumlocution_rate": (n_circum / denom) if denom > 0 else float("nan"),
        })
        print(
            f"[circumlocution] {row['subject_id']} 처리 완료 "
            f"(circumlocution={n_circum}, direct={n_direct}, descriptive={n_descriptive})"
        )

    df = pd.DataFrame(rows)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"저장 완료: {out_path} ({df.shape[0]} rows, {df.shape[1]} cols)")
    if failed:
        print(f"[warn] LLM 응답 실패로 NaN 처리된 subject {len(failed)}명: {failed}")


if __name__ == "__main__":
    main()
