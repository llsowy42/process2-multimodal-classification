"""MFA TextGrid 기반 SFT·PFT 발화 속도 및 휴지 특징 계산.

- 과제 간 원시 차이·표준화 차이·비율 계산
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import textgrid

TASK_DURATION_SEC = 60.0  # SFT/PFT 모두 1분 고정 과제
DEFAULT_MIN_PAUSE = "0.05"  # 기본 최소 휴지 길이(초)

# 과제 간 차이 계산 대상 지표
METRICS = [
    "speech_rate",
    "pause_count",
    "mean_pause_dur",
    "pause_ratio",
    "articulation_rate",
]


def find_word_tier(tg: "textgrid.TextGrid"):
    """TextGrid의 단어 계층 탐색."""
    for tier in tg.tiers:
        if "word" in tier.name.lower():
            return tier
    for tier in tg.tiers:
        if isinstance(tier, textgrid.IntervalTier):
            return tier
    raise ValueError("word tier를 찾을 수 없습니다")


def read_intervals(textgrid_path: Path):
    """TextGrid의 단어 구간·무음 구간·계층 시작 및 종료 시각 반환."""
    tg = textgrid.TextGrid.fromFile(str(textgrid_path))
    tier = find_word_tier(tg)
    intervals = list(tier.intervals)
    if not intervals:
        return [], [], 0.0, 0.0

    words = [iv for iv in intervals if iv.mark.strip() != ""]
    silences = [iv for iv in intervals if iv.mark.strip() == ""]
    return words, silences, float(tier.minTime), float(tier.maxTime)


class _Span:
    """절삭한 구간의 시작·종료 시각 및 표식 보관."""
    __slots__ = ("minTime", "maxTime", "mark")

    def __init__(self, min_time, max_time, mark):
        self.minTime, self.maxTime, self.mark = min_time, max_time, mark


def truncate_intervals(words, silences, tier_start, tier_end, task_duration):
    """과제 시간 기준 단어·무음 구간 제한.

    - 과제 종료 시각을 넘는 무음 구간의 길이 절삭
    """
    cutoff = tier_start + task_duration
    if tier_end <= cutoff:
        return words, silences, tier_end, 0.0

    kept_words = [w for w in words if float(w.minTime) < cutoff]
    kept_silences = []
    for s in silences:
        start = float(s.minTime)
        if start >= cutoff:
            continue
        end = min(float(s.maxTime), cutoff)
        if end > start:
            kept_silences.append(_Span(start, end, ""))

    return kept_words, kept_silences, cutoff, tier_end - cutoff


def compute_task_metrics(words, silences, tier_start, tier_end,
                         min_pause_sec, duration_mode, task_duration,
                         truncated_by=0.0):
    """TextGrid 한 건의 발화 속도·휴지·조음 시간 지표 계산."""
    observed_duration = tier_end - tier_start

    if duration_mode == "fixed":
        denom = task_duration
        # 고정 과제 시간과 TextGrid 종료 시각 간 미관측 시간 기록
        trailing_silence = max(task_duration - observed_duration, 0.0)
    else:  # observed — v1 동작
        denom = observed_duration
        trailing_silence = 0.0

    denom = max(denom, 1e-6)

    pauses = [iv for iv in silences
              if (iv.maxTime - iv.minTime) >= min_pause_sec]
    pause_count = len(pauses)
    # 평균 휴지 길이의 과제 내 휴지 구간 사용
    pause_dur_sum = sum(float(iv.maxTime - iv.minTime) for iv in pauses)
    # 미발화 전체 시간 = 휴지 + 과제 종료 전 중단 구간
    total_silence = pause_dur_sum + trailing_silence

    n_words = len(words)
    # threshold 미만 무음: 조음 시간에 포함 (관례적 정의)
    phonation_time = max(denom - total_silence, 1e-6)

    # 첫 반응 지연 (Cho et al. 2021 first response time 정의)
    first_response_latency = (
        float(words[0].minTime) - tier_start if words else np.nan
    )

    return {
        "n_words": n_words,
        "speech_rate": n_words / denom,
        "pause_count": pause_count,
        # 휴지 0건의 평균 휴지 길이 NaN 처리
        "mean_pause_dur": (pause_dur_sum / pause_count) if pause_count > 0 else np.nan,
        # 과제 시간 중 미발화 비율 (중단 구간 포함)
        "pause_ratio": total_silence / denom,
        "articulation_rate": n_words / phonation_time,
        # 정렬 및 시간 진단 지표
        "observed_duration": observed_duration,
        "trailing_silence": trailing_silence,
        "first_response_latency": first_response_latency,
        "truncated_by": truncated_by,  # 과제 시간 초과 구간의 절삭 길이
    }


def safe_ratio(a, b):
    """안전한 비율 계산 및 분모 0·결측 시 NaN 반환."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(np.abs(b) > 1e-9, a / b, np.nan)
    return out


def _zscore_by_threshold(df: pd.DataFrame, col: str) -> pd.Series:
    """최소 휴지 길이별 z점수 계산.

    - 상수 그룹의 유효값에 대한 z점수 0 적용
    """
    grp = df.groupby("min_pause_sec")[col]
    mean = grp.transform("mean")
    sd = grp.transform("std", ddof=0)

    z = (df[col] - mean) / sd
    # 상수 그룹의 유효값 0 표준화 및 원본 결측 유지
    degenerate = ~(sd > 1e-12)
    return z.mask(degenerate & df[col].notna(), 0.0)


def add_diff_columns(df: pd.DataFrame) -> pd.DataFrame:
    """SFT·PFT 간 원시 차이·표준화 차이·비율 컬럼 추가."""
    for metric in METRICS:
        sft, pft = f"sft_{metric}", f"pft_{metric}"
        df[f"r_{metric}"] = safe_ratio(df[sft], df[pft])

    for metric in METRICS:
        zs = _zscore_by_threshold(df, f"sft_{metric}")
        zp = _zscore_by_threshold(df, f"pft_{metric}")
        df[f"dz_{metric}"] = zs - zp

    return df


def print_diagnostics(df: pd.DataFrame, pause_dump: pd.DataFrame, task_duration):
    """녹음 길이 및 SFT·PFT 무음 길이 분포 출력."""
    print("\n" + "=" * 62)
    print("진단 1) TextGrid 실제 길이가 과제 길이(%.1fs)와 맞는가?" % task_duration)
    print("=" * 62)
    one = df[df["min_pause_sec"] == df["min_pause_sec"].min()]
    for task in ("sft", "pft"):
        # 절삭 전 원본 길이 기준 집계
        col = one[f"{task}_observed_duration"] + one[f"{task}_truncated_by"]
        over = one[f"{task}_truncated_by"] > 0
        print(f"  {task.upper():4s} min={col.min():6.2f}  median={col.median():6.2f}  "
              f"max={col.max():6.2f}  "
              f"<{task_duration - 1:.0f}s={100 * (col < task_duration - 1).mean():5.1f}%  "
              f">{task_duration:.0f}s={100 * over.mean():5.1f}%")
    print("  → 판단 기준: median이 과제 길이 근처 = 녹음 온전, fixed 분모 적합")
    print("  → 집계 기준: 절삭 전 원본 길이(observed_duration + truncated_by)")

    if pause_dump is not None and not pause_dump.empty:
        print("\n" + "=" * 62)
        print("진단 2) 짧은 무음이 SFT/PFT에 비대칭으로 들어가는가?")
        print("=" * 62)
        for lo, hi in [(0.0, 0.05), (0.05, 0.15), (0.15, 0.30), (0.30, 1e9)]:
            row = []
            for task in ("SFT", "PFT"):
                sub = pause_dump[pause_dump["task"] == task]
                frac = ((sub["pause_dur"] >= lo) & (sub["pause_dur"] < hi)).mean()
                row.append(frac * 100)
            label = f"[{lo:.2f}, {hi:.2f})" if hi < 1e9 else f"[{lo:.2f}, inf)"
            print(f"  {label:>16s}  SFT {row[0]:5.1f}%   PFT {row[1]:5.1f}%   "
                  f"차이 {row[1] - row[0]:+5.1f}%p")
        print("  → 판단 기준: 특정 과제에 짧은 무음 편중 시 threshold 상향 검토")
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--textgrid-dir", default="data/interim/textgrids")
    parser.add_argument("--output",
                        default="outputs/features/fluency_diff_features_v2.parquet")
    parser.add_argument("--min-pause", default=DEFAULT_MIN_PAUSE,
                        help="pause 최소 길이(초). 콤마로 여러 개 주면 스윕. 예: 0.05,0.15,0.3,0.5")
    parser.add_argument("--duration-mode", choices=["fixed", "observed"], default="fixed",
                        help="speech_rate 분모. fixed=과제 고정 길이(권장), observed=TextGrid 실제 길이(v1 동작)")
    parser.add_argument("--task-duration", type=float, default=TASK_DURATION_SEC)
    parser.add_argument("--no-truncate", action="store_false", dest="truncate",
                        help="과제 길이 초과분을 자르지 않는다(기본은 자름). "
                             "안 자르면 오래 말한 피험자의 speech_rate가 과대평가된다")
    parser.add_argument("--dump-pause-durations", default=None,
                        help="모든 무음 구간 길이를 parquet으로 저장(threshold 미적용). 히스토그램 확인용")
    args = parser.parse_args()

    thresholds = [float(x) for x in args.min_pause.split(",") if x.strip()]

    textgrid_dir = Path(args.textgrid_dir)
    if not textgrid_dir.is_dir():
        raise FileNotFoundError(f"{textgrid_dir} 가 없습니다")
    subject_dirs = sorted(p for p in textgrid_dir.iterdir() if p.is_dir())
    if not subject_dirs:
        raise FileNotFoundError(f"{textgrid_dir} 밑에 subject 폴더가 없습니다")

    rows = []
    pause_rows = []
    n_skipped = 0
    n_truncated = 0  # 절삭 대상 참가자·과제 쌍의 수

    for subject_dir in subject_dirs:
        subject_id = subject_dir.name
        task_files = {}
        for task in ("SFT", "PFT"):
            found = sorted(subject_dir.glob(f"*__{task}.TextGrid"))
            if len(found) > 1:
                print(f"[warn] {subject_id}: {task} TextGrid가 {len(found)}개, 첫 번째 사용")
            if found:
                task_files[task] = found[0]

        if len(task_files) < 2:
            missing = {"SFT", "PFT"} - set(task_files)
            print(f"[skip] {subject_id}: {'/'.join(sorted(missing))} TextGrid 누락")
            n_skipped += 1
            continue

        parsed = {}
        for task, path in task_files.items():
            try:
                words, silences, t0, t1 = read_intervals(path)
            except Exception as exc:
                print(f"[skip] {subject_id}: {task} 파싱 실패 ({exc})")
                parsed = None
                break
            cut = 0.0
            if args.truncate:
                words, silences, t1, cut = truncate_intervals(
                    words, silences, t0, t1, args.task_duration)
                if cut > 0:
                    n_truncated += 1
            parsed[task] = (words, silences, t0, t1, cut)
        if parsed is None:
            n_skipped += 1
            continue

        # 절삭 후 무음 구간 길이 기록
        for task, (_, silences, _, _, _) in parsed.items():
            for iv in silences:
                pause_rows.append({
                    "subject_id": subject_id,
                    "task": task,
                    "pause_dur": float(iv.maxTime - iv.minTime),
                })

        for thr in thresholds:
            row = {"subject_id": subject_id, "min_pause_sec": thr}
            for task in ("SFT", "PFT"):
                words, silences, t0, t1, cut = parsed[task]
                m = compute_task_metrics(words, silences, t0, t1, thr,
                                         args.duration_mode, args.task_duration,
                                         truncated_by=cut)
                for key, val in m.items():
                    row[f"{task.lower()}_{key}"] = val
            rows.append(row)

    if not rows:
        print("처리된 subject가 없습니다.", file=sys.stderr)
        sys.exit(1)

    df = pd.DataFrame(rows)
    df = add_diff_columns(df)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    pause_df = pd.DataFrame(pause_rows)
    if args.dump_pause_durations and not pause_df.empty:
        dump_path = Path(args.dump_pause_durations)
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        pause_df.to_parquet(dump_path, index=False)
        print(f"무음 길이 덤프: {dump_path} ({len(pause_df)} intervals)")

    print(f"\n저장 완료: {out_path} ({df.shape[0]} rows, {df.shape[1]} cols)")
    print(f"  subject {df['subject_id'].nunique()}명 × threshold {len(thresholds)}개"
          f" (skip {n_skipped}명), duration-mode={args.duration_mode}")
    if args.truncate:
        print(f"  {args.task_duration:.0f}초 초과로 잘라낸 녹음: {n_truncated}개 (subject×task 기준)")
    else:
        print("  ⚠ 잘라내기 꺼짐(--no-truncate). 과제 길이를 넘긴 피험자는 speech_rate가 과대평가된다")

    print_diagnostics(df, pause_df, args.task_duration)


if __name__ == "__main__":
    main()
