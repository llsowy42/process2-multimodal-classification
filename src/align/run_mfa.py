"""Montreal Forced Aligner 기반 음성·전사문 정렬.

- MFA용 corpus 구성 및 TextGrid 생성 여부 확인
"""

import argparse
import shutil
import subprocess
from pathlib import Path

MFA_ENV = "process2-mfa"
DICTIONARY = "english_us_arpa"
ACOUSTIC_MODEL = "english_us_arpa"


def build_corpus(audio_dir: Path, transcript_dir: Path, corpus_dir: Path):
    """참가자별 WAV 심볼릭 링크와 LAB 전사 파일 구성."""
    if corpus_dir.exists():
        shutil.rmtree(corpus_dir)
    corpus_dir.mkdir(parents=True)

    n = 0
    skipped = []
    stems_in_corpus = []
    for wav_path in sorted(audio_dir.rglob("*.wav")):
        subject_id = wav_path.parent.name
        stem = wav_path.stem  # e.g. PROCESS-2_rec__001__CTD
        txt_path = transcript_dir / subject_id / f"{stem}.txt"
        if not txt_path.exists():
            print(f"[skip] 전사문 없음: {txt_path}")
            skipped.append((subject_id, stem, "transcript missing"))
            continue

        dest_dir = corpus_dir / subject_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        (dest_dir / f"{stem}.wav").symlink_to(wav_path.resolve())
        (dest_dir / f"{stem}.lab").write_text(txt_path.read_text(encoding="utf-8").strip(), encoding="utf-8")
        n += 1
        stems_in_corpus.append(stem)

    print(f"corpus 구성 완료: {n}개 utterance -> {corpus_dir}")
    if skipped:
        print(f"[warn] corpus 구성 단계에서 스킵된 utterance {len(skipped)}개:")
        for subject_id, stem, reason in skipped:
            print(f"  - {subject_id}/{stem}: {reason}")
    return n, stems_in_corpus


def run_align(corpus_dir: Path, output_dir: Path, num_jobs: int, log_path: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "conda", "run", "-n", MFA_ENV,
        "mfa", "align",
        str(corpus_dir), DICTIONARY, ACOUSTIC_MODEL, str(output_dir),
        "--clean", "-j", str(num_jobs),
    ]
    print("실행:", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)

    # 표준 출력 및 표준 오류 전체 저장
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        "===== STDOUT =====\n" + result.stdout + "\n===== STDERR =====\n" + result.stderr,
        encoding="utf-8",
    )
    print(f"MFA 전체 로그 저장: {log_path} (특정 utterance 실패 이유는 여기서 grep으로 찾을 것)")
    print(result.stdout[-3000:])
    if result.returncode != 0:
        print(result.stderr[-3000:])
        raise RuntimeError(f"mfa align 실패 (exit={result.returncode}). 전체 로그: {log_path}")
    print(f"정렬 완료 -> {output_dir}")


def verify_alignment_coverage(stems_in_corpus, output_dir: Path, log_path: Path):
    """corpus 입력별 TextGrid 생성 여부 확인 및 누락 목록 반환."""
    produced_stems = {p.stem for p in output_dir.rglob("*.TextGrid")}
    missing = sorted(set(stems_in_corpus) - produced_stems)

    if not missing:
        print(f"정렬 커버리지 확인: corpus {len(stems_in_corpus)}개 전부 TextGrid 생성됨")
        return missing

    print(f"[warn] TextGrid가 안 만들어진 utterance {len(missing)}개 (corpus {len(stems_in_corpus)}개 중):")
    log_text = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
    for stem in missing:
        # 누락 파일에 대한 로그 항목 검색
        matching_lines = [line for line in log_text.splitlines() if stem in line]
        reason = matching_lines[-1].strip() if matching_lines else "로그에서 관련 줄을 못 찾음 (전체 로그 직접 확인 필요)"
        print(f"  - {stem}: {reason}")
    return missing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio-dir", default="data/raw/audio")
    parser.add_argument("--transcript-dir", default="data/raw/transcripts")
    parser.add_argument("--corpus-dir", default="data/interim/mfa_corpus")
    parser.add_argument("--output-dir", default="data/interim/textgrids")
    parser.add_argument("--num-jobs", type=int, default=4)
    parser.add_argument("--log-path", default="data/interim/mfa_align_full.log")
    args = parser.parse_args()

    n, stems_in_corpus = build_corpus(Path(args.audio_dir), Path(args.transcript_dir), Path(args.corpus_dir))
    if n == 0:
        raise SystemExit("corpus에 정렬할 utterance가 없습니다")
    run_align(Path(args.corpus_dir), Path(args.output_dir), args.num_jobs, Path(args.log_path))
    verify_alignment_coverage(stems_in_corpus, Path(args.output_dir), Path(args.log_path))


if __name__ == "__main__":
    main()
