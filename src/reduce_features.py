"""음성·텍스트 임베딩의 모달리티별 PCA.

- 학습 통계 기반 임베딩 결측값 대체와 유창성 차이 재표준화
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

NON_FEATURE_COLS = {"subject_id", "label", "mmse"}

# 과제 간 z점수 차이 계산 대상 지표
DZ_METRICS = ["speech_rate", "pause_count", "mean_pause_dur", "pause_ratio", "articulation_rate"]


def split_columns(df: pd.DataFrame):
    audio_cols = [c for c in df.columns if c.startswith("audio_")]
    text_cols = [c for c in df.columns if c.startswith("text_")]
    embed_cols = {"audio": audio_cols, "text": text_cols}
    keep_cols = [
        c for c in df.columns
        if c not in NON_FEATURE_COLS and c not in audio_cols and c not in text_cols
    ]
    return embed_cols, keep_cols


def recompute_dz_columns(train_out: pd.DataFrame, test_out: pd.DataFrame, train_df: pd.DataFrame, test_df: pd.DataFrame):
    """학습 데이터의 과제별 평균·표준편차 기준 z점수 및 과제 간 차이 재계산."""
    for metric in DZ_METRICS:
        sft_col, pft_col = f"sft_{metric}", f"pft_{metric}"
        dz_col = f"dz_{metric}"
        if sft_col not in train_df.columns or pft_col not in train_df.columns:
            continue  # 입력에 없는 지표 생략

        for src_col in (sft_col, pft_col):
            train_mean = train_df[src_col].mean()
            train_std = train_df[src_col].std(ddof=0)
            degenerate = not (train_std > 1e-12) or pd.isna(train_std)

            def zscore(series, mean=train_mean, std=train_std, degenerate=degenerate):
                if degenerate:
                    return series.where(series.isna(), 0.0)
                return (series - mean) / std

            train_out[f"_z_{src_col}"] = zscore(train_df[src_col])
            test_out[f"_z_{src_col}"] = zscore(test_df[src_col])

        train_out[dz_col] = train_out[f"_z_{sft_col}"] - train_out[f"_z_{pft_col}"]
        test_out[dz_col] = test_out[f"_z_{sft_col}"] - test_out[f"_z_{pft_col}"]

    # 임시 z점수 컬럼 정리
    tmp_cols = [c for c in train_out.columns if c.startswith("_z_")]
    train_out.drop(columns=tmp_cols, inplace=True, errors="ignore")
    test_out.drop(columns=[c for c in tmp_cols if c in test_out.columns], inplace=True, errors="ignore")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/processed/train.parquet")
    parser.add_argument("--test", default="data/processed/test.parquet")
    parser.add_argument("--train-out", default="data/processed/train_reduced.parquet")
    parser.add_argument("--test-out", default="data/processed/test_reduced.parquet")
    parser.add_argument("--n-components", type=int, default=20,
                         help="음성·텍스트 각각의 PCA 컴포넌트 수 (기본값 20)")
    parser.add_argument("--report-out", default="outputs/reports/pca_report.json")
    args = parser.parse_args()

    train_df = pd.read_parquet(args.train)
    test_df = pd.read_parquet(args.test)

    embed_cols, keep_cols = split_columns(train_df)
    id_cols = [c for c in NON_FEATURE_COLS if c in train_df.columns]

    train_out = train_df[id_cols + keep_cols].copy()
    test_out = test_df[id_cols + keep_cols].copy()

    # 학습 통계 기준 과제 간 z점수 차이 재계산
    recompute_dz_columns(train_out, test_out, train_df, test_df)

    report = {}
    for modality, cols in embed_cols.items():
        if not cols:
            continue

        n_samples = len(train_df)
        n_components = min(args.n_components, n_samples - 1, len(cols))
        if n_components < 1:
            print(f"[warn] {modality}: 표본/차원이 너무 적어 PCA 스킵 (n_samples={n_samples}, n_cols={len(cols)}) -> 원본 유지")
            train_out[cols] = train_df[cols].values
            test_out[cols] = test_df[cols].values
            continue

        train_block = train_df[cols].values.astype(float)
        test_block = test_df[cols].values.astype(float)
        # 결측 차원이 하나 이상인 참가자 집계
        train_missing = np.isnan(train_block).any(axis=1)
        test_missing = np.isnan(test_block).any(axis=1)
        if train_missing.any() or test_missing.any():
            # 차원별 학습 평균을 이용한 결측값 대체
            col_means = np.nanmean(train_block, axis=0)
            all_nan_cols = np.isnan(col_means)
            if all_nan_cols.any():
                # 학습 표본에서 전부 결측인 임베딩 차원 검사
                bad_idx = [cols[i] for i in np.where(all_nan_cols)[0]]
                raise ValueError(
                    f"{modality}: train에서 아예 관측된 적 없는 차원이 있어 평균 대체가 "
                    f"불가능합니다 ({len(bad_idx)}개, 예: {bad_idx[:5]}). 해당 피처 추출기를 "
                    "다시 확인할 것."
                )
            print(f"[warn] {modality}: train {train_missing.sum()}명, test {test_missing.sum()}명 "
                  "행에 결측 차원이 1개 이상 있음 -> train 평균(컬럼별)으로 대체 후 PCA 진행")
            train_block = np.where(np.isnan(train_block), col_means, train_block)
            test_block = np.where(np.isnan(test_block), col_means, test_block)

        pca = PCA(n_components=n_components, random_state=42)
        train_reduced = pca.fit_transform(train_block)  # 학습 데이터 기준 PCA 적합
        test_reduced = pca.transform(test_block)

        reduced_cols = [f"{modality}_pca_{i}" for i in range(n_components)]
        train_out[reduced_cols] = train_reduced
        test_out[reduced_cols] = test_reduced

        explained = float(np.sum(pca.explained_variance_ratio_))
        report[modality] = {
            "original_dim": len(cols),
            "n_components": n_components,
            "explained_variance_ratio_sum": explained,
        }
        print(f"[{modality}] {len(cols)}차원 -> {n_components}차원 (누적 설명분산 {explained:.1%})")

    Path(args.train_out).parent.mkdir(parents=True, exist_ok=True)
    train_out.to_parquet(args.train_out, index=False)
    test_out.to_parquet(args.test_out, index=False)

    Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"train_reduced: {train_out.shape}, test_reduced: {test_out.shape}")
    print(f"저장: {args.train_out}, {args.test_out}")
    print(f"dz_* {len(DZ_METRICS)}개 컬럼을 train 통계 기준으로 누수 없이 재계산했습니다.")


if __name__ == "__main__":
    main()
