"""Stage 2e — SFT clustering/switching(Troyer 방법) + PFT 음소 클러스터링 + intrusion/perseveration 추출.

- 배경: fluency_diff.py(speech rate/pause 등 타이밍 지표)는 audio 임베딩에 암묵적으로
  포함될 가능성이 높은 저수준 정보 — 상위 인지 구조 지표 보강 목적으로 추가
- SFT(동물 이름대기): 의미 카테고리(farm/pets/wild/birds/sea/insects/reptiles/rodents) 내
  연속 발화 정도(clustering, 의미기억 반영) + 카테고리 전환 횟수(switching, 실행기능 반영)
- PFT(음소 유창성): 첫 2글자 공유 여부 기준 음소 유사 클러스터링 근사
- 공통 지표: intrusion(카테고리/음소 조건 불일치 단어), perseveration(동일 단어 반복)
- n_correct_words: 카테고리/글자 조건 충족 고유 단어 수(중복/침입어 제외).
  Oh et al. 2019(Dement Neurocogn Disord) 보고: switching(AUC 0.823) 다음 단일 지표(AUC 0.742)

입력: data/processed/manifest.parquet (ingest.py 산출물, transcript 컬럼 포함)
출력: outputs/features/fluency_clustering_features.parquet
  [subject_id, sft_cluster_size, sft_n_switches, sft_n_intrusions, sft_n_perseverations,
              sft_n_correct_words, sft_n_novel_subcategories,
              pft_cluster_size, pft_n_switches, pft_n_intrusions, pft_n_perseverations,
              pft_n_correct_words,
              d_cluster_size, d_n_switches]
"""

import argparse
import re
from pathlib import Path

import pandas as pd

ANIMAL_CATEGORIES = {
    "farm": {"cow", "pig", "horse", "sheep", "goat", "chicken", "duck", "goose", "turkey", "donkey", "rooster", "hen", "lamb", "calf"},
    "pets": {"dog", "cat", "hamster", "rabbit", "canary", "parakeet", "gerbil"},
    "wild": {"lion", "tiger", "elephant", "giraffe", "zebra", "monkey", "gorilla", "bear", "wolf", "fox", "deer", "leopard", "cheetah", "rhino", "hippo"},
    "birds": {"eagle", "hawk", "owl", "sparrow", "robin", "crow", "parrot", "penguin", "ostrich", "peacock", "pigeon", "swan", "flamingo"},
    "sea": {"whale", "dolphin", "shark", "fish", "octopus", "seal", "crab", "lobster", "jellyfish", "starfish", "salmon", "tuna"},
    "insects": {"ant", "bee", "butterfly", "spider", "fly", "mosquito", "beetle", "grasshopper", "ladybug", "moth", "wasp"},
    "reptiles": {"snake", "lizard", "turtle", "crocodile", "alligator", "frog", "toad", "gecko", "chameleon"},
    "rodents": {"mouse", "rat", "squirrel", "chipmunk", "beaver", "hedgehog"},
}
WORD_TO_CATEGORY = {}
_DUPLICATE_WORDS = {}
for _cat, _words in ANIMAL_CATEGORIES.items():
    for _w in _words:
        if _w in WORD_TO_CATEGORY:
            _DUPLICATE_WORDS.setdefault(_w, [WORD_TO_CATEGORY[_w]]).append(_cat)
        WORD_TO_CATEGORY[_w] = _cat
if _DUPLICATE_WORDS:
    raise ValueError(
        f"ANIMAL_CATEGORIES에 두 카테고리에 동시에 속한 단어가 있습니다: {_DUPLICATE_WORDS}. "
        "WORD_TO_CATEGORY가 마지막 카테고리로 조용히 덮어써서 분류가 뒤틀리니 먼저 정리할 것."
    )

# 복수형까지 매칭시키기 위한 역방향 사전 (정규/불규칙 복수형 -> 단수 표제어)
_IRREGULAR_PLURALS = {
    "wolves": "wolf", "calves": "calf", "leaves": "leaf",  # -f/-fe -> -ves
    "geese": "goose", "mice": "mouse", "feet": "foot",
}


def match_animal_word(token: str):
    """토큰-동물 단어(단수/복수) 매칭 시 (표제어, 카테고리) 반환, 미매칭 시 None.

    목적: 규칙 복수형("dogs"/"cats") 미등록으로 인한 intrusion 오분류 방지.
    처리 범위: 규칙 변화(-s, -es) + 대표 불규칙 변화 — 형태소 분석기 수준의
    전체 커버리지는 아니며, 처리 범위 밖 예외 존재 가능.
    """
    if token in WORD_TO_CATEGORY:
        return token, WORD_TO_CATEGORY[token]
    if token in _IRREGULAR_PLURALS:
        lemma = _IRREGULAR_PLURALS[token]
        if lemma in WORD_TO_CATEGORY:
            return lemma, WORD_TO_CATEGORY[lemma]
    if token.endswith("es") and token[:-2] in WORD_TO_CATEGORY:
        return token[:-2], WORD_TO_CATEGORY[token[:-2]]
    if token.endswith("s") and token[:-1] in WORD_TO_CATEGORY:
        return token[:-1], WORD_TO_CATEGORY[token[:-1]]
    return None


FILLER_WORDS = {"um", "umm", "uh", "uhh", "er", "erm", "hmm"}
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "and", "or", "but", "to", "of",
    "in", "on", "at", "it", "he", "she", "they", "his", "her", "their", "this", "that",
    "there", "with", "for", "as", "be", "been", "being", "has", "have", "had", "i", "you",
}


def tokenize(text: str):
    return re.findall(r"[a-zA-Z']+", text.lower())


def _cluster_stats(key_seq):
    """동일 key(카테고리/음소그룹) 연속 구간(run) 단위 평균 크기·전환 횟수 계산.

    key_seq 비어있을 때 반환값: 0.0이 아닌 NaN — "군집 없음"과 "군집 개념 미정의" 구분."""
    if not key_seq:
        return float("nan"), float("nan")
    run_sizes = []
    current_run = 1
    n_switches = 0
    for i in range(1, len(key_seq)):
        if key_seq[i] == key_seq[i - 1]:
            current_run += 1
        else:
            run_sizes.append(current_run)
            current_run = 1
            n_switches += 1
    run_sizes.append(current_run)
    return sum(run_sizes) / len(run_sizes), n_switches


def analyze_sft(tokens):
    seen = set()
    key_seq = []
    n_intrusions = 0
    n_perseverations = 0
    for t in tokens:
        matched = match_animal_word(t)
        if matched is not None:
            lemma, category = matched
            if lemma in seen:
                n_perseverations += 1
            else:
                seen.add(lemma)
                key_seq.append(category)
        elif t not in STOPWORDS and t not in FILLER_WORDS:
            n_intrusions += 1

    cluster_size, n_switches = _cluster_stats(key_seq)
    return {
        "cluster_size": cluster_size,
        "n_switches": n_switches,
        "n_intrusions": n_intrusions,
        "n_perseverations": n_perseverations,
        "n_correct_words": len(seen),
        # 접촉한 하위범주 개수 (cluster_size=평균 뭉침 크기와는 별개 지표)
        # 참고: NC vs MCI 비교에서 cluster_size 비유의, novel subcategory 수 유의 보고(PMC4076742)
        "n_novel_subcategories": len(set(key_seq)),
    }


def _pft_lemma(token: str) -> str:
    """PFT는 사전이 없는 open-vocabulary라 규칙 기반 간이 단수화만 적용.
    "gas"/"class"처럼 -s로 끝나는 단수 단어를 잘못 자를 수 있는 휴리스틱."""
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("es") and len(token) > 3:
        return token[:-2]
    if token.endswith("s") and not token.endswith("ss") and len(token) > 2:
        return token[:-1]
    return token


def analyze_pft(tokens, required_letter):
    seen = set()
    key_seq = []
    n_intrusions = 0
    n_perseverations = 0
    for t in tokens:
        if t in FILLER_WORDS or t in STOPWORDS:
            continue
        if not t.startswith(required_letter):
            n_intrusions += 1
            continue
        lemma = _pft_lemma(t)
        if lemma in seen:
            n_perseverations += 1
        else:
            seen.add(lemma)
            # 음소 유사도 근사: 첫 2글자(두음) 기준 클러스터링
            key_seq.append(lemma[:2] if len(lemma) >= 2 else lemma)

    cluster_size, n_switches = _cluster_stats(key_seq)
    return {
        "cluster_size": cluster_size,
        "n_switches": n_switches,
        "n_intrusions": n_intrusions,
        "n_perseverations": n_perseverations,
        "n_correct_words": len(seen),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/processed/manifest.parquet")
    parser.add_argument("--pft-letter", default="p", help="PFT 과제에서 요구되는 시작 글자")
    parser.add_argument("--output", default="outputs/features/fluency_clustering_features.parquet")
    args = parser.parse_args()

    manifest = pd.read_parquet(args.manifest)
    sft_df = manifest[manifest["task"] == "SFT"]
    pft_df = manifest[manifest["task"] == "PFT"]

    per_subject = {}
    seen_sft, seen_pft = set(), set()
    for _, row in sft_df.iterrows():
        sid = row["subject_id"]
        if sid in seen_sft:
            print(f"[warn] {sid}: SFT 행이 manifest에 중복 -> 마지막 것으로 덮어써짐")
        seen_sft.add(sid)
        stats = analyze_sft(tokenize(row["transcript"] or ""))
        per_subject.setdefault(sid, {}).update({f"sft_{k}": v for k, v in stats.items()})

    for _, row in pft_df.iterrows():
        sid = row["subject_id"]
        if sid in seen_pft:
            print(f"[warn] {sid}: PFT 행이 manifest에 중복 -> 마지막 것으로 덮어써짐")
        seen_pft.add(sid)
        stats = analyze_pft(tokenize(row["transcript"] or ""), args.pft_letter)
        per_subject.setdefault(sid, {}).update({f"pft_{k}": v for k, v in stats.items()})

    rows = []
    n_both, n_sft_only, n_pft_only = 0, 0, 0
    for sid, vals in per_subject.items():
        row = {"subject_id": sid, **vals}
        has_sft = "sft_cluster_size" in vals
        has_pft = "pft_cluster_size" in vals
        if has_sft and has_pft:
            row["d_cluster_size"] = vals["sft_cluster_size"] - vals["pft_cluster_size"]
            row["d_n_switches"] = vals["sft_n_switches"] - vals["pft_n_switches"]
            n_both += 1
        elif has_sft:
            n_sft_only += 1
        elif has_pft:
            n_pft_only += 1
        rows.append(row)

    # 미계산 값(정답 단어 0개 시 cluster_size, 단일 과제만 존재 시 d_*): 0이 아닌 NaN 유지
    # — "값 0"과 "미정의" 혼동 방지
    df = pd.DataFrame(rows)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    print(f"저장 완료: {out_path} ({df.shape[0]} rows, {df.shape[1]} cols)")
    print(f"SFT+PFT 둘 다 있음: {n_both}명, SFT만: {n_sft_only}명, PFT만: {n_pft_only}명")


if __name__ == "__main__":
    main()