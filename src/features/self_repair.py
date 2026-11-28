"""Stage 2f — CTD 전사문 자기수정(self-repair/self-correction) 탐지.

- 대상 현상: 화자가 발화 중 스스로 멈추고 고치는 경우(단어 대치, 재시작, 명시적 정정 표현)
  — 치매 담화분석 문헌(Cummings 2019, Pragmatics & Society; conversational repair 연구) 반복 보고 특징
  - 관련 보고: AD 환자군의 자기수정 "시도" 빈도는 정상군보다 높은 경향, 다만 수정의
    적절성까지는 본 스크립트의 판별 범위 밖 (시도 빈도만 집계)
- 판별 방식: 규칙 기반 파서로는 포착 어려운 화용론적 현상 — 로컬 LLM(llm_local.py,
  기본 Llama-3.1-8B-Instruct) 사용. 민감 임상 데이터 특성상 외부 API 미사용
- 한계: LLM 판별은 근사치, 사람 채점과 완전 일치 보장 없음 — 실사용 전 소규모 표본
  직접 채점 후 LLM 간 일치도(agreement) 검증 필요
- 프라이버시: LLM 응답은 타입 라벨(word_substitution/restart/explicit_correction)만
  포함, 전사문 원문 비인용 — 캐시 파일(outputs/features/.cache/self_repair/)에도
  발화 원문 미저장

입력: data/processed/manifest.parquet (ingest.py 산출물, transcript 컬럼 포함)
출력: outputs/features/self_repair_features.parquet
  [subject_id, self_repair_count, self_repair_rate]
  self_repair_rate = self_repair_count / 총 단어 수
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
    """self_repairs 목록만 신뢰하고 count 필드는 보지 않음 — count는 모델이 문자열/bool/
    목록과 불일치하는 값으로 채워도 그대로 쓰일 위험이 있어 애초에 안 봄(bool은
    Python에서 int의 서브타입이라 isinstance(True, int)가 True로 나오는 함정도 있음).
    self_repairs가 list가 아니거나 원소에 허용 라벨 밖의 값이 있으면 무효 -> None
    (호출부가 파싱 실패와 동일하게 NaN 처리)."""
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
            prompt_version="v2",  # v1: reparandum/repair 원문을 캐시에 저장하던 구버전, 미사용
            overwrite_cache=args.overwrite_cache,
            # 관찰된 실패 패턴: "restart"/"word_substitution" 두 라벨을 교대로 무한
            # 반복하다 max_new_tokens에서 절삭됨(그리디 디코딩 루프). 해당 반복 단위는
            # 토크나이저 기준 9토큰 — no_repeat_ngram_size=9로 그 루프만 차단.
            # (단일 라벨 3회 연속 반복은 12토큰 주기라 영향 없음, circumlocution.py에는
            # 미적용 — 그쪽은 항목별 공통 키가 반복되는 구조라 n-gram 차단이 부적합)
            no_repeat_ngram_size=9,
            cache_allowed_keys={"self_repairs", "count"},
        )
        if result is None:
            # LLM 응답 파싱 실패 — "자기수정 0회"와 구분하기 위해 0이 아닌 NaN으로 기록
            rows.append({
                "subject_id": row["subject_id"],
                "self_repair_count": float("nan"),
                "self_repair_rate": float("nan"),
            })
            failed.append(row["subject_id"])
            print(f"[self_repair] {row['subject_id']} 처리 실패 (LLM 응답 파싱 실패 -> NaN)")
            continue

        count = extract_repair_count(result)
        if count is None:
            # self_repairs 자체가 list가 아니거나 허용 라벨 밖의 값을 포함 — JSON 문법은
            # 맞지만 스키마가 틀린 경우라 파싱 실패와 동일하게 NaN(0회와 구분)
            rows.append({
                "subject_id": row["subject_id"],
                "self_repair_count": float("nan"),
                "self_repair_rate": float("nan"),
            })
            failed.append(row["subject_id"])
            print(f"[self_repair] {row['subject_id']} 처리 실패 (self_repairs 스키마 불일치 -> NaN)")
            continue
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
        print(f"[warn] LLM 파싱 실패로 NaN 처리된 subject {len(failed)}명: {failed}")


if __name__ == "__main__":
    main()
