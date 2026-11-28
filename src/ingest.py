"""Stage 1 — PROCESS-2 raw 데이터 + metadata.csv 통합, manifest 생성·검증.

- 입력: data/raw/{subject}/{subject}__{SFT,PFT,CTD}.wav/.txt, data/raw/metadata.csv
- 출력: data/processed/manifest.parquet (subject×task 단위)
- 검증 항목: 필수 컬럼 존재, diagnosis/split 값 범위, train:test 비율, subject당 task
  3종 존재, subject-task 중복, metadata-manifest 간 label/split 일치
"""

import argparse
from pathlib import Path

import pandas as pd


TASKS = ("SFT", "PFT", "CTD")

VALID_DIAGNOSIS = {"HC", "MCI", "Dementia"}
VALID_SPLITS = {"train", "test"}

EXPECTED_TRAIN_RATIO = 0.8
TRAIN_RATIO_TOLERANCE = 0.1


REQUIRED_METADATA_COLUMNS = {
    "IDs",
    "diagnosis",
    "age",
    "gender",
    "MMSE",
    "Split",
}


def load_metadata(metadata_path: Path) -> pd.DataFrame:
    """
    PROCESS-2 metadata.csv 로드 및 기본 검증
    """

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"metadata.csv를 찾을 수 없습니다: "
            f"{metadata_path.resolve()}"
        )

    metadata = pd.read_csv(
        metadata_path,
        dtype={"IDs": str},
    )

    missing = REQUIRED_METADATA_COLUMNS - set(metadata.columns)

    if missing:
        raise ValueError(
            "metadata.csv에 필요한 컬럼이 없습니다: "
            f"{sorted(missing)}\n"
            f"현재 컬럼: {list(metadata.columns)}"
        )

    metadata = metadata.copy()

    metadata = metadata.rename(
        columns={"IDs": "subject_id"}
    )

    metadata["subject_id"] = (
        metadata["subject_id"]
        .astype(str)
        .str.strip()
    )

    metadata["split"] = (
        metadata["Split"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    metadata["diagnosis"] = (
        metadata["diagnosis"]
        .astype(str)
        .str.strip()
    )

    # --------------------------------------------------
    # diagnosis 검사
    # --------------------------------------------------

    invalid_diagnosis = (
        set(metadata["diagnosis"].unique())
        - VALID_DIAGNOSIS
    )

    if invalid_diagnosis:
        raise ValueError(
            "diagnosis에 예상 밖의 값이 있습니다: "
            f"{sorted(invalid_diagnosis)}\n"
            f"허용값: {sorted(VALID_DIAGNOSIS)}"
        )

    # --------------------------------------------------
    # split 값 검사
    # --------------------------------------------------

    invalid_splits = (
        set(metadata["split"].unique())
        - VALID_SPLITS
    )

    if invalid_splits:
        raise ValueError(
            "Split에 예상 밖의 값이 있습니다: "
            f"{sorted(invalid_splits)}\n"
            f"허용값: {sorted(VALID_SPLITS)}"
        )

    # --------------------------------------------------
    # train:test 비율 검사
    # --------------------------------------------------

    split_counts = metadata["split"].value_counts(
        normalize=True
    )

    train_ratio = split_counts.get(
        "train",
        0.0,
    )

    if abs(
        train_ratio - EXPECTED_TRAIN_RATIO
    ) > TRAIN_RATIO_TOLERANCE:

        raise ValueError(
            f"train 비율이 예상 범위("
            f"80%±{TRAIN_RATIO_TOLERANCE * 100:.0f}%p)를 "
            f"벗어났습니다: 실제 {train_ratio:.1%} "
            f"(split 값 분포: "
            f"{metadata['split'].value_counts().to_dict()})"
        )

    # --------------------------------------------------
    # subject_id 중복 검사
    # --------------------------------------------------

    duplicated = metadata[
        "subject_id"
    ].duplicated(
        keep=False
    )

    if duplicated.any():

        dup_rows = (
            metadata.loc[
                duplicated
            ]
            .sort_values("subject_id")
        )

        raise ValueError(
            "metadata.csv에 중복 참가자가 있습니다:\n"
            f"{dup_rows}"
        )

    return metadata


def read_transcript(path: Path) -> str:
    """
    수동 transcript 로드

    환자 transcript 내용을 화면에 출력하지 않음
    """

    # utf-8-sig: BOM 없는 파일은 utf-8과 동일하게 읽히고, BOM 있는 파일은 BOM을 제거하고
    # 읽음 — 둘 다 한 인코딩으로 처리 가능해서 try/except로 나눌 필요가 없음
    text = path.read_text(encoding="utf-8-sig")

    return text.strip()


def build_manifest(
    raw_dir: Path,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    """
    참가자 × task 단위 manifest 생성
    """

    if not raw_dir.exists():
        raise FileNotFoundError(
            f"raw 폴더 없음: {raw_dir.resolve()}"
        )

    metadata_index = metadata.set_index(
        "subject_id"
    )

    rows = []

    subject_dirs = sorted(
        path
        for path in raw_dir.glob(
            "PROCESS-2_rec__*"
        )
        if path.is_dir()
    )

    if not subject_dirs:
        raise FileNotFoundError(
            f"{raw_dir.resolve()} 아래에서 "
            "PROCESS-2_rec__* 폴더를 찾지 못했습니다."
        )

    print(
        f"참가자 폴더 발견: "
        f"{len(subject_dirs)}개"
    )

    for subject_dir in subject_dirs:

        subject_id = subject_dir.name

        if subject_id not in metadata_index.index:
            raise ValueError(
                f"{subject_id}가 metadata.csv에 없습니다."
            )

        meta = metadata_index.loc[
            subject_id
        ]

        for task in TASKS:

            wav_path = (
                subject_dir
                / f"{subject_id}__{task}.wav"
            )

            txt_path = (
                subject_dir
                / f"{subject_id}__{task}.txt"
            )

            if not wav_path.exists():
                raise FileNotFoundError(
                    f"WAV 없음: {wav_path}"
                )

            if not txt_path.exists():
                raise FileNotFoundError(
                    f"Transcript 없음: {txt_path}"
                )

            transcript = read_transcript(
                txt_path
            )

            rows.append(
                {
                    "subject_id": subject_id,
                    "task": task,

                    "audio_path": str(
                        wav_path.resolve()
                    ),

                    "transcript_path": str(
                        txt_path.resolve()
                    ),

                    "transcript": transcript,

                    "label": meta[
                        "diagnosis"
                    ],

                    "age": meta[
                        "age"
                    ],

                    "gender": meta[
                        "gender"
                    ],

                    "mmse": meta[
                        "MMSE"
                    ],

                    "split": meta[
                        "split"
                    ],
                }
            )

    manifest = pd.DataFrame(rows)

    return manifest


def validate_manifest(
    manifest: pd.DataFrame,
    metadata: pd.DataFrame,
) -> None:
    """
    데이터 누락 / 중복 / split leakage 기본 검사
    """

    # --------------------------------------------------
    # 1. subject-task 중복 검사
    # --------------------------------------------------

    duplicated = manifest.duplicated(
        ["subject_id", "task"],
        keep=False
    )

    if duplicated.any():
        dup_rows = (
            manifest.loc[
                duplicated,
                ["subject_id", "task"]
            ]
            .sort_values(["subject_id", "task"])
        )

        raise ValueError(
            "중복된 subject-task가 있습니다:\n"
            f"{dup_rows}"
        )

    # --------------------------------------------------
    # 2. 참가자당 SFT/PFT/CTD 3개인지 확인
    # --------------------------------------------------

    counts = (
        manifest
        .groupby("subject_id")["task"]
        .nunique()
    )

    invalid = counts[
        counts != len(TASKS)
    ]

    if not invalid.empty:
        raise ValueError(
            "3개 task가 모두 존재하지 않는 참가자가 있습니다:\n"
            f"{invalid}"
        )

    # --------------------------------------------------
    # 3. split 검사
    # --------------------------------------------------

    found_splits = set(
        manifest["split"]
        .dropna()
        .unique()
    )

    unknown = (
        found_splits
        - VALID_SPLITS
    )

    if unknown:
        raise ValueError(
            f"알 수 없는 Split 값: {unknown}"
        )

    # --------------------------------------------------
    # 4. 동일 subject가 train/test 양쪽에 있는지 검사
    # --------------------------------------------------

    subject_split_counts = (
        manifest
        .groupby("subject_id")["split"]
        .nunique()
    )

    leakage = subject_split_counts[
        subject_split_counts > 1
    ]

    if not leakage.empty:
        raise ValueError(
            "동일 참가자가 train/test 양쪽에 존재합니다."
        )

    # --------------------------------------------------
    # 5. metadata에는 있는데 파일 폴더가 없는 참가자 검사
    # --------------------------------------------------

    manifest_subjects = set(
        manifest["subject_id"].unique()
    )

    metadata_subjects = set(
        metadata["subject_id"].unique()
    )

    missing_subjects = (
        metadata_subjects
        - manifest_subjects
    )

    if missing_subjects:
        print(
            "[WARNING] metadata에는 있지만 "
            "raw 폴더가 없는 참가자 수:",
            len(missing_subjects),
        )

    # --------------------------------------------------
    # 6. manifest와 metadata 재검증
    # --------------------------------------------------

    metadata_lookup = (
        metadata
        .set_index("subject_id")[
            ["diagnosis", "split"]
        ]
    )

    manifest_lookup = (
        manifest[
            [
                "subject_id",
                "label",
                "split",
            ]
        ]
        .drop_duplicates("subject_id")
        .set_index("subject_id")
    )

    common_subjects = (
        metadata_lookup.index
        .intersection(
            manifest_lookup.index
        )
    )

    mismatched_label = (
        manifest_lookup.loc[
            common_subjects,
            "label",
        ]
        !=
        metadata_lookup.loc[
            common_subjects,
            "diagnosis",
        ]
    )

    if mismatched_label.any():

        bad_ids = (
            mismatched_label[
                mismatched_label
            ]
            .index
            .tolist()
        )

        raise ValueError(
            "manifest의 label이 metadata의 diagnosis와 "
            f"다른 참가자가 있습니다: {bad_ids}"
        )

    mismatched_split = (
        manifest_lookup.loc[
            common_subjects,
            "split",
        ]
        !=
        metadata_lookup.loc[
            common_subjects,
            "split",
        ]
    )

    if mismatched_split.any():

        bad_ids = (
            mismatched_split[
                mismatched_split
            ]
            .index
            .tolist()
        )

        raise ValueError(
            "manifest의 split이 metadata의 split과 "
            f"다른 참가자가 있습니다: {bad_ids}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PROCESS-2 audio/transcript/metadata 통합 manifest 생성"
    )

    parser.add_argument(
        "--raw-dir",
        default="data/raw",
        help="PROCESS-2 raw 데이터 폴더",
    )

    parser.add_argument(
        "--metadata",
        default="data/raw/metadata.csv",
        help="metadata.csv 경로",
    )

    parser.add_argument(
        "--output",
        default="data/processed/manifest.parquet",
        help="생성할 manifest parquet 경로",
    )

    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    metadata_path = Path(args.metadata)
    output_path = Path(args.output)

    # 1. metadata 로드 및 검증
    metadata = load_metadata(metadata_path)

    print(
        f"metadata 참가자 수: "
        f"{len(metadata)}"
    )

    # 2. manifest 생성
    manifest = build_manifest(
        raw_dir,
        metadata,
    )

    # 3. manifest 검증
    validate_manifest(
        manifest,
        metadata,
    )

    # 4. 저장 폴더 생성
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 5. parquet 저장
    manifest.to_parquet(
        output_path,
        index=False,
    )

    # 6. 결과 요약
    print()
    print("=" * 70)
    print("PROCESS-2 Ingest 완료")
    print("=" * 70)

    print(
        f"저장 위치: "
        f"{output_path.resolve()}"
    )

    print(
        f"참가자 수: "
        f"{manifest['subject_id'].nunique()}"
    )

    print(
        f"전체 task row 수: "
        f"{len(manifest)}"
    )

    print()

    print("Split:")
    print(
        manifest[
            ["subject_id", "split"]
        ]
        .drop_duplicates()
        ["split"]
        .value_counts()
    )

    print()

    print("Diagnosis:")
    print(
        manifest[
            ["subject_id", "label"]
        ]
        .drop_duplicates()
        ["label"]
        .value_counts()
    )

    print()

    print("Task:")
    print(
        manifest[
            "task"
        ].value_counts()
    )

    print()

    print(
        "MMSE 보유 참가자:",
        manifest[
            [
                "subject_id",
                "mmse",
            ]
        ]
        .drop_duplicates(
            "subject_id"
        )
        ["mmse"]
        .notna()
        .sum(),
    )


if __name__ == "__main__":
    main()