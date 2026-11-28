"""Stage 2e — 음질/운율(jitter/shimmer/F0/HNR) 음향 특징 추출.

- 근거 문헌: MCI 판별 유의 보고된 저수준 음향 물리량(Ding et al. 2024 JMIR Aging;
  Themistocleous, Eckerström & Kokkinakis 2020 PLOS ONE)
- 산출 방식: audio_embed.py의 HuBERT/WavLM 신경망 임베딩과 별개로,
  parselmouth(Praat 바인딩)로 wav에서 직접 계산
- 지표:
  - jitter_local: 성대 진동 주기(period) 사이클 간 미세 흔들림
  - shimmer_local: 성대 진동 진폭(amplitude) 사이클 간 미세 흔들림
  - f0_mean/f0_std: 음높이(pitch) 평균/변동폭 (억양 단조화 여부)
  - hnr_mean: harmonics-to-noise ratio, 저값일수록 쉰소리/거친 소리
- 과제 범위: 기본 CTD만 (근거 문헌이 연속 발화 과제 기준 검증, SFT/PFT는 단어 나열형
  유창성 과제로 침묵 구간이 많아 동일 해석 근거 없음) — --tasks로 SFT/PFT 탐색적 추가 가능

입력: data/processed/manifest.parquet (subject x task, audio_path 컬럼)
출력: outputs/features/voice_quality_features.parquet
  [subject_id, vq_{task}_{jitter_local,shimmer_local,f0_mean,f0_std,hnr_mean}]
  (해당 task 오디오 부재 또는 분석 실패 시 그 task 값만 NaN, subject 행은 유지)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import parselmouth
from parselmouth.praat import call

METRICS = ["jitter_local", "shimmer_local", "f0_mean", "f0_std", "hnr_mean"]

# 사람 음성으로서 타당한 범위 (이 밖이면 피치 추적/정렬 실패로 의심)
F0_PLAUSIBLE_RANGE = (50.0, 500.0)
JITTER_PLAUSIBLE_MAX = 0.1   # 문헌상 jitter local은 보통 0~수 % 수준
SHIMMER_PLAUSIBLE_MAX = 0.3
HNR_PLAUSIBLE_RANGE = (-20.0, 40.0)


def compute_voice_quality(wav_path: Path, f0min: float = 75.0, f0max: float = 500.0) -> dict:
    if not wav_path.exists():
        raise FileNotFoundError(f"오디오 파일 없음: {wav_path}")

    snd = parselmouth.Sound(str(wav_path))

    pitch = snd.to_pitch(pitch_floor=f0min, pitch_ceiling=f0max)
    f0_values = pitch.selected_array["frequency"]
    voiced = f0_values[f0_values > 0]
    f0_mean = float(np.mean(voiced)) if voiced.size > 0 else float("nan")
    f0_std = float(np.std(voiced)) if voiced.size > 0 else float("nan")

    try:
        point_process = call([snd, pitch], "To PointProcess (cc)")
        jitter_local = float(call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3))
        shimmer_local = float(
            call([snd, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        )
    except Exception:
        jitter_local = float("nan")
        shimmer_local = float("nan")

    try:
        harmonicity = snd.to_harmonicity_cc(minimum_pitch=f0min)
        hnr_values = harmonicity.values[harmonicity.values > -200]  # -200=무성 구간(undefined)
        hnr_mean = float(np.mean(hnr_values)) if hnr_values.size > 0 else float("nan")
    except Exception:
        hnr_mean = float("nan")

    return {
        "jitter_local": jitter_local,
        "shimmer_local": shimmer_local,
        "f0_mean": f0_mean,
        "f0_std": f0_std,
        "hnr_mean": hnr_mean,
    }


def check_plausibility(metrics: dict, subject_id: str, task: str) -> list:
    """산출값의 사람 음성 타당 범위 확인, 범위 밖 항목은 경고 문자열 리스트로 반환
    (값 자체는 변경하지 않고 로그만 기록)."""
    warnings = []
    f0_mean = metrics.get("f0_mean")
    if f0_mean is not None and np.isfinite(f0_mean):
        if not (F0_PLAUSIBLE_RANGE[0] <= f0_mean <= F0_PLAUSIBLE_RANGE[1]):
            warnings.append(f"f0_mean={f0_mean:.1f}Hz가 타당 범위{F0_PLAUSIBLE_RANGE} 밖 (피치 추적 실패 의심)")

    jitter = metrics.get("jitter_local")
    if jitter is not None and np.isfinite(jitter):
        if jitter < 0 or jitter > JITTER_PLAUSIBLE_MAX:
            warnings.append(f"jitter_local={jitter:.4f}가 타당 범위(0~{JITTER_PLAUSIBLE_MAX}) 밖")

    shimmer = metrics.get("shimmer_local")
    if shimmer is not None and np.isfinite(shimmer):
        if shimmer < 0 or shimmer > SHIMMER_PLAUSIBLE_MAX:
            warnings.append(f"shimmer_local={shimmer:.4f}가 타당 범위(0~{SHIMMER_PLAUSIBLE_MAX}) 밖")

    hnr = metrics.get("hnr_mean")
    if hnr is not None and np.isfinite(hnr):
        if not (HNR_PLAUSIBLE_RANGE[0] <= hnr <= HNR_PLAUSIBLE_RANGE[1]):
            warnings.append(f"hnr_mean={hnr:.1f}가 타당 범위{HNR_PLAUSIBLE_RANGE} 밖")

    for w in warnings:
        print(f"[warn] {subject_id}/{task}: {w}")
    return warnings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/processed/manifest.parquet")
    parser.add_argument("--tasks", default="CTD",
                         help="쉼표로 구분. 기본 CTD만(문헌 근거 있는 유일한 과제). "
                              "탐색적으로 SFT,PFT까지 보고 싶으면 예: --tasks CTD,SFT,PFT")
    parser.add_argument("--f0min", type=float, default=75.0)
    parser.add_argument("--f0max", type=float, default=500.0)
    parser.add_argument("--output", default="outputs/features/voice_quality_features.parquet")
    args = parser.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    manifest = pd.read_parquet(args.manifest)

    rows = []
    n_success = {task: 0 for task in tasks}
    n_failed = {task: 0 for task in tasks}
    n_missing_task = {task: 0 for task in tasks}
    n_plausibility_warnings = 0
    for subject_id, group in manifest.groupby("subject_id"):
        row = {"subject_id": subject_id}
        for task in tasks:
            task_rows = group[group["task"] == task]

            if len(task_rows) > 1:
                print(f"[warn] {subject_id}/{task}: manifest에 중복 행 {len(task_rows)}개 -> 첫 번째만 사용")

            if task_rows.empty:
                for metric in METRICS:
                    row[f"vq_{task}_{metric}"] = float("nan")
                n_missing_task[task] += 1
                continue

            wav_path = Path(task_rows.iloc[0]["audio_path"])
            try:
                metrics = compute_voice_quality(wav_path, args.f0min, args.f0max)
                if check_plausibility(metrics, subject_id, task):
                    n_plausibility_warnings += 1
                n_success[task] += 1
            except Exception as e:
                print(f"[warn] {subject_id}/{task}: 음질 특징 추출 실패 ({type(e).__name__}: {e}) -> NaN 처리")
                metrics = {m: float("nan") for m in METRICS}
                n_failed[task] += 1
            for metric, value in metrics.items():
                row[f"vq_{task}_{metric}"] = value
        rows.append(row)
        print(f"[voice_quality] {subject_id} 처리 완료")

    df = pd.DataFrame(rows)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    print(f"저장 완료: {out_path} ({df.shape[0]} rows, {df.shape[1]} cols)")
    print(f"전체 참가자: {df.shape[0]}명")
    print("과제별 성공/실패/누락:")
    for task in tasks:
        print(f"  - {task}: 성공 {n_success[task]}, 추출실패 {n_failed[task]}, 오디오없음 {n_missing_task[task]}")
    print(f"타당성 범위를 벗어난 값이 있었던 (subject, task) 수: {n_plausibility_warnings}")


if __name__ == "__main__":
    main()
