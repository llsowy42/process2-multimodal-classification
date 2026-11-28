"""Stage 3 — audio/text/fluency_diff 특징 + manifest(subject metadata)를 subject_id 기준으로 join.

입력:
  outputs/features/audio_features.parquet    [subject_id, task, dim_0..N]
  outputs/features/text_features.parquet     [subject_id, task, dim_0..N]
  outputs/features/fluency_diff_features_v2.parquet  [subject_id, ...] (subject당 1행)
  outputs/features/fluency_clustering_features.parquet  [subject_id, ...] (SFT clustering/switching, PFT 음소클러스터링)
  outputs/features/self_repair_features.parquet  [subject_id, ...] (CTD 자기수정, LLM 기반)
  outputs/features/circumlocution_features.parquet  [subject_id, ...] (CTD 우회적 표현, LLM 기반)
  outputs/features/voice_quality_features.parquet  [subject_id, vq_{CTD,SFT,PFT}_*] (jitter/shimmer/F0/HNR)
  data/processed/manifest.parquet  (src/ingest.py 산출물)
    subject×task 단위: subject_id, task, audio_path, transcript_path, transcript,
                        label, age, gender, mmse, split
    -> subject 단위 metadata만 추출해서 사용 (label/age/gender/mmse/split는 task별로 동일한 값)

출력:
  data/processed/fused_features.parquet (전체)
  data/processed/train.parquet / test.parquet (split 컬럼 기준, 없으면 stratified 80/20 생성)
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

LABEL_ORDER = ["HC", "MCI", "Dementia"]  # ordinal 순서 고정
SUBJECT_META_COLS = ["subject_id", "label", "age", "gender", "mmse", "split"]


def pivot_wide(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    dim_cols = [c for c in df.columns if c.startswith("dim_")]
    wide = df.pivot(index="subject_id", columns="task", values=dim_cols)
    wide.columns = [f"{prefix}_{task}_{dim}" for dim, task in wide.columns]
    return wide.reset_index()


def load_subject_metadata(manifest_path: Path) -> pd.DataFrame:
    """manifest.parquet(subject x task)에서 subject 단위 metadata 추출."""
    manifest = pd.read_parquet(manifest_path)
    metadata = manifest[SUBJECT_META_COLS].drop_duplicates(subset="subject_id").reset_index(drop=True)
    return metadata


def assert_one_row_per_subject(df: pd.DataFrame, name: str) -> None:
    """subject_id당 1행인지 확인. 위반 시 merge가 행을 곱해서 참가자 단위를 깨뜨림
    (예: fluency_diff.py를 threshold 스윕 모드로 돌린 결과를 그대로 넘긴 경우)."""
    dup = df["subject_id"].duplicated()
    if dup.any():
        dup_ids = sorted(df.loc[dup, "subject_id"].unique())
        raise ValueError(
            f"{name}에 subject_id가 중복된 행이 {len(dup_ids)}명 있습니다 — "
            "참가자당 1행이어야 merge가 안전합니다(예: --min-pause 스윕 결과를 그대로 넘기면 "
            f"이렇게 됩니다). 중복 subject_id: {dup_ids[:5]}{'...' if len(dup_ids) > 5 else ''}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio-features", default="outputs/features/audio_features.parquet")
    parser.add_argument("--text-features", default="outputs/features/text_features.parquet")
    parser.add_argument("--fluency-features", default="outputs/features/fluency_diff_features_v2.parquet")
    parser.add_argument("--fluency-clustering", default="outputs/features/fluency_clustering_features.parquet")
    parser.add_argument("--self-repair", default="outputs/features/self_repair_features.parquet")
    parser.add_argument("--circumlocution", default="outputs/features/circumlocution_features.parquet")
    parser.add_argument("--voice-quality", default="outputs/features/voice_quality_features.parquet")
    parser.add_argument("--manifest", default="data/processed/manifest.parquet")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    audio_wide = pivot_wide(pd.read_parquet(args.audio_features), "audio")
    text_wide = pivot_wide(pd.read_parquet(args.text_features), "text")
    fluency = pd.read_parquet(args.fluency_features)
    fluency_clustering = pd.read_parquet(args.fluency_clustering)
    self_repair = pd.read_parquet(args.self_repair)
    circumlocution = pd.read_parquet(args.circumlocution)
    voice_quality = pd.read_parquet(args.voice_quality)
    metadata = load_subject_metadata(Path(args.manifest))

    for df, name in [
        (fluency, "fluency_diff_features_v2.parquet"),
        (fluency_clustering, "fluency_clustering_features.parquet"),
        (self_repair, "self_repair_features.parquet"),
        (circumlocution, "circumlocution_features.parquet"),
        (voice_quality, "voice_quality_features.parquet"),
    ]:
        assert_one_row_per_subject(df, name)

    # 전체 left join 적용.
    # 목적: 일부 feature 스크립트의 특정 subject 산출 실패(MFA 정렬 실패, LLM JSON 파싱
    # 실패, 오디오 처리 오류 등) 시 해당 subject의 나머지 feature까지 inner join으로
    # 소실되는 상황 방지. 결측치는 NaN 유지, LightGBM의 네이티브 NaN 처리에 위임.
    fused = metadata.merge(audio_wide, on="subject_id", how="left")
    fused = fused.merge(text_wide, on="subject_id", how="left")
    fused = fused.merge(fluency, on="subject_id", how="left")
    fused = fused.merge(fluency_clustering, on="subject_id", how="left")
    fused = fused.merge(self_repair, on="subject_id", how="left")
    fused = fused.merge(circumlocution, on="subject_id", how="left")
    fused = fused.merge(voice_quality, on="subject_id", how="left")

    dropped = set(metadata["subject_id"]) - set(fused["subject_id"])
    if dropped:
        print(f"[warn] 특징 일부 누락으로 제외된 subject {len(dropped)}명: {sorted(dropped)[:5]}...")

    unexpected_labels = set(fused["label"].unique()) - set(LABEL_ORDER)
    if unexpected_labels:
        raise ValueError(
            f"label 값이 LABEL_ORDER({LABEL_ORDER})와 안 맞습니다: {unexpected_labels}. "
            "원본 diagnosis 값 표기를 확인하고 LABEL_ORDER나 매핑을 맞춰주세요."
        )
    fused["label"] = pd.Categorical(fused["label"], categories=LABEL_ORDER, ordered=True)
    if "gender" in fused.columns:
        fused["gender"] = fused["gender"].astype("category").cat.codes

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fused.to_parquet(output_dir / "fused_features.parquet", index=False)

    if "split" in fused.columns:
        train_df = fused[fused["split"] == "train"].drop(columns=["split"])
        test_df = fused[fused["split"] == "test"].drop(columns=["split"])
        print("predefined split 컬럼 사용")
    else:
        train_df, test_df = train_test_split(
            fused, test_size=args.test_size, random_state=args.seed, stratify=fused["label"]
        )
        print(f"[warn] metadata에 split 컬럼이 없어 stratified {1-args.test_size:.0%}/{args.test_size:.0%} 랜덤 분할 생성 (seed={args.seed})")

    train_df.to_parquet(output_dir / "train.parquet", index=False)
    test_df.to_parquet(output_dir / "test.parquet", index=False)

    print(f"fused: {fused.shape}, train: {train_df.shape}, test: {test_df.shape}")
    print("train label 분포:\n", train_df["label"].value_counts())
    print("test label 분포:\n", test_df["label"].value_counts())


if __name__ == "__main__":
    main()
