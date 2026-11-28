"""Stage 2g — CTD 전사문 우회적 표현(circumlocution) 탐지.

- 판별 방식: information_units.py의 표준 Cookie Theft IU 목록 기준, 개념별로
  (1) direct(직접 명명) / (2) circumlocution(우회적 설명) / (3) absent(미언급) 중
  로컬 LLM으로 분류. IU 목록이 "원래 언급했어야 할 대상"의 기준 역할
- 배경 문헌: 우회적 표현은 단어 인출 실패(word-finding failure)의 대표적 보상 전략으로
  치매 담화 문헌에서 반복 보고(Cummings 2019, Pragmatics & Society)
- v1 대비 변경점: CTD는 자유 서술 과제라 특정 단어 언급이 의무가 아님 — "미명명" 단독
  기준은 단어인출 실패와 문체적 선택을 구분 못함(v1 관찰: HC군에서도 MCI/Dementia
  수준의 우회적 표현 검출). v2는 "미명명" + "머뭇거림/자기수정 등 인출 곤란 흔적"을
  동시 요구, 흔적 없으면 descriptive(임상적 의미 없는 문체적 선택)로 분리 분류
- 민감 데이터 보호: self_repair.py와 동일하게 로컬 LLM만 사용(llm_local.py)
- 한계: LLM 판별은 근사치 — 실사용 전 소규모 표본 직접 채점 후 일치도 검증 필요

입력: data/processed/manifest.parquet
출력: outputs/features/circumlocution_features.parquet
  [subject_id, circumlocution_count, direct_naming_count, descriptive_count, circumlocution_rate]
  circumlocution_rate = circumlocution_count / (circumlocution_count + direct_naming_count + descriptive_count)
  (분자: 인출 곤란 흔적이 있는 우회적 표현만. 분모: descriptive 포함(언급은 됐으므로),
   absent 제외)
"""

import argparse
from pathlib import Path

import pandas as pd

from information_units import INFORMATION_UNITS
from llm_local import generate_json

# 동사 활용형 중복(fall/falling 등) 중 원형만 남겨 LLM에 더 명확한 목록을 제공
_DUPLICATE_FORMS = {"fall", "reach", "take", "steal", "wash", "dry", "overflow", "laugh"}
CORE_UNITS = sorted(u for u in INFORMATION_UNITS if u not in _DUPLICATE_FORMS)
VALID_STATUSES = {"direct", "circumlocution", "descriptive", "absent"}


def extract_statuses(items):
    """items가 CORE_UNITS를 정확히 1번씩 덮는 유효한 스키마인지 확인 후 status 목록 반환.
    자료형이 기대(list of {unit: str, status: str})와 다르면 set/get 연산에서 바로
    TypeError/AttributeError가 나므로, 집합 연산 전에 먼저 타입을 확인 — 무효하면 None
    (호출부가 파싱 실패와 동일하게 NaN 처리)."""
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
                         help="JSON 파싱 실패 시 원본 모델 응답을 출력 (로컬 트러블슈팅 전용, "
                              "이 스크립트는 unit/status 라벨만 요청하므로 대체로 안전하지만 "
                              "모델이 지시를 안 따르면 전사문 문구가 섞여 나올 수 있음)")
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
            prompt_version="v2",  # v1: 머뭇거림 조건 없이 "미명명"만으로 판단하던 구버전, 미사용
            overwrite_cache=args.overwrite_cache,
            debug=args.debug,
            cache_allowed_keys={"items"},
        )
        if result is None:
            # LLM 응답 파싱 실패 — "전부 0건"과 구분하기 위해 0이 아닌 NaN으로 기록
            rows.append({
                "subject_id": row["subject_id"],
                "circumlocution_count": float("nan"),
                "direct_naming_count": float("nan"),
                "descriptive_count": float("nan"),
                "circumlocution_rate": float("nan"),
            })
            failed.append(row["subject_id"])
            print(f"[circumlocution] {row['subject_id']} 처리 실패 (LLM 응답 파싱 실패 -> NaN)")
            continue

        # 문법은 맞지만 내용이 스키마를 안 지킨 경우(자료형이 기대와 다름, unit
        # 누락/중복/미등록, status 오타 등)도 JSON 파싱 성공과 구분해서 NaN 처리 —
        # 안 그러면 "0건"처럼 보이는 조용한 오답이 됨
        statuses = extract_statuses(result.get("items"))
        if statuses is None:
            rows.append({
                "subject_id": row["subject_id"],
                "circumlocution_count": float("nan"),
                "direct_naming_count": float("nan"),
                "descriptive_count": float("nan"),
                "circumlocution_rate": float("nan"),
            })
            failed.append(row["subject_id"])
            print(f"[circumlocution] {row['subject_id']} 처리 실패 "
                  f"(items가 CORE_UNITS 스키마와 불일치 -> NaN)")
            continue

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
        print(f"[warn] LLM 파싱 실패로 NaN 처리된 subject {len(failed)}명: {failed}")


if __name__ == "__main__":
    main()