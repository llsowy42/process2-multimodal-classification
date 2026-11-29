"""공식 train 학습 및 공식 test 탐색 평가."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from feature_cols import NON_FEATURE_COLS

LABEL_ORDER = ["HC", "MCI", "Dementia"]


def get_features(df: pd.DataFrame, exclude_prefixes: tuple = (), exclude_exact: tuple = ()):
    exclude = set(NON_FEATURE_COLS) | set(exclude_exact)
    feature_cols = [
        c for c in df.columns
        if c not in exclude and not c.startswith(exclude_prefixes)
    ]
    return df[feature_cols].values, feature_cols


def build_lgb_params(seed, min_child_samples, num_leaves, min_split_gain, class_weight):
    return dict(
        objective="multiclass", num_class=3, random_state=seed, verbosity=-1,
        deterministic=True, force_row_wise=True,
        min_child_samples=min_child_samples, num_leaves=num_leaves,
        min_split_gain=min_split_gain, class_weight=class_weight,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/processed/train_reduced.parquet")
    parser.add_argument("--test", default="data/processed/test_reduced.parquet")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-child-samples", type=int, default=5)
    parser.add_argument("--num-leaves", type=int, default=15)
    parser.add_argument("--min-split-gain", type=float, default=0.0)
    parser.add_argument("--exclude-audio-embedding", action="store_true")
    parser.add_argument("--exclude-hnr", action="store_true")
    parser.add_argument("--exclude-columns", default="")
    parser.add_argument("--model-out", default="outputs/models/classifier_val_selected.txt")
    parser.add_argument("--report-out", default="outputs/reports/train_val_test_report.json")
    args = parser.parse_args()

    label_to_idx = {name: i for i, name in enumerate(LABEL_ORDER)}
    exclude_prefixes = ("audio_pca_",) if args.exclude_audio_embedding else ()
    exclude_exact = ("vq_CTD_hnr_mean",) if args.exclude_hnr else ()
    if args.exclude_columns:
        exclude_exact = exclude_exact + tuple(c.strip() for c in args.exclude_columns.split(",") if c.strip())
    if args.exclude_audio_embedding:
        print("[exclude-audio-embedding] audio_pca_* 20개 컬럼 제외하고 평가")
    if args.exclude_hnr:
        print("[exclude-hnr] vq_CTD_hnr_mean 1개 컬럼 제외하고 평가")
    if args.exclude_columns:
        print(f"[exclude-columns] {exclude_exact} 제외하고 평가")

    train_df = pd.read_parquet(args.train)
    test_df = pd.read_parquet(args.test)

    # 공식 test 분할의 필수 클래스 확인
    test_labels = set(test_df["label"])
    missing_labels = [label for label in LABEL_ORDER if label not in test_labels]
    if missing_labels:
        raise SystemExit(f"test 분할에 누락된 클래스: {', '.join(missing_labels)}")

    y_train = train_df["label"].map(label_to_idx).values
    y_test = test_df["label"].map(label_to_idx).values
    print(f"train: {len(train_df)}명, test: {len(test_df)}명 (validation 분할 없음)")
    print("train 진단 분포:", train_df["label"].value_counts().to_dict())

    X_train, feature_cols = get_features(train_df, exclude_prefixes, exclude_exact)
    X_test, test_feature_cols = get_features(test_df, exclude_prefixes, exclude_exact)
    if feature_cols != test_feature_cols:
        raise ValueError(
            "train/test의 feature 컬럼 순서 또는 구성이 다릅니다 — ndarray로 넘기면 "
            "위치 기반이라 이 상태로 학습/평가하면 조용히 잘못된 결과가 나옵니다.\n"
            f"train에만 있음: {set(feature_cols) - set(test_feature_cols)}\n"
            f"test에만 있음: {set(test_feature_cols) - set(feature_cols)}"
        )

    lgb_params = build_lgb_params(args.seed, args.min_child_samples, args.num_leaves, args.min_split_gain, "balanced")

    model = lgb.LGBMClassifier(**lgb_params)
    model.fit(X_train, y_train)

    test_pred = model.predict(X_test)
    test_macro_f1 = f1_score(y_test, test_pred, average="macro")
    test_uar = recall_score(y_test, test_pred, average="macro")
    test_accuracy = accuracy_score(y_test, test_pred)
    cm = confusion_matrix(y_test, test_pred, labels=list(range(len(LABEL_ORDER))))

    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(args.model_out)

    report = {
        "evaluation_type": "exploratory",
        "exclude_audio_embedding": args.exclude_audio_embedding,
        "exclude_hnr": args.exclude_hnr,
        "exclude_columns": list(exclude_exact),
        "train_n": len(train_df),
        "test_n": len(test_df),
        "test_macro_f1": float(test_macro_f1),
        "test_uar": float(test_uar),
        "test_accuracy": float(test_accuracy),
        "confusion_matrix": cm.tolist(),
        "label_order": LABEL_ORDER,
        "n_features": len(feature_cols),
    }
    Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== 공식 test 탐색 평가 ===")
    print(f"test macro-F1={test_macro_f1:.4f}, UAR={test_uar:.4f}, accuracy={test_accuracy:.4f}")
    print(f"confusion matrix ({LABEL_ORDER}):\n{cm}")
    print(f"\n모델 저장: {args.model_out}")
    print(f"리포트 저장: {args.report_out}")


if __name__ == "__main__":
    main()
