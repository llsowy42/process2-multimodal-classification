"""SFT 의미 군집과 PFT 음소 군집 특징 추출.

- 군집 크기·전환·침입·반복 지표 산출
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

# 동물 복수형의 단수 표제어 매핑
_IRREGULAR_PLURALS = {
    "wolves": "wolf", "calves": "calf", "leaves": "leaf",  # -f/-fe -> -ves
    "geese": "goose", "mice": "mouse", "feet": "foot",
}


def match_animal_word(token: str):
    """동물 단어의 단수·복수 표기 매칭.

    - 매칭 시 표제어·범주 반환, 미매칭 시 None 반환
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
    """연속 의미 범주 또는 음소 그룹의 평균 군집 크기·전환 횟수 계산.

    - 빈 입력의 군집 크기 NaN 처리
    """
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
        # 출현한 고유 하위범주 수 집계
        "n_novel_subcategories": len(set(key_seq)),
    }


def _pft_lemma(token: str) -> str:
    """PFT 단어의 규칙 기반 단수형 변환."""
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

    # 미계산 군집 크기 및 과제 간 차이의 NaN 유지
    df = pd.DataFrame(rows)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    print(f"저장 완료: {out_path} ({df.shape[0]} rows, {df.shape[1]} cols)")
    print(f"SFT+PFT 둘 다 있음: {n_both}명, SFT만: {n_sft_only}명, PFT만: {n_pft_only}명")


if __name__ == "__main__":
    main()