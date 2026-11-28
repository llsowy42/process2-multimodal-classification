"""Stage 2c(전처리) — MFA 정렬 실행.

- 입력 구조: data/raw/audio, data/raw/transcripts (subject 폴더 하위 {subject}__{task}.wav/.txt)
- 처리: MFA corpus 포맷(동일 폴더 .wav + .lab 짝)으로 재구성 후 정렬 실행, TextGrid 생성
- 실행 환경: MFA는 process2-ml과 별도 conda env(process2-mfa)에 설치 — `conda run`으로 호출

사용법:
    python src/align/run_mfa.py
    python src/align/run_mfa.py --audio-dir data/raw/audio --transcript-dir data/raw/transcripts
"""

import argparse
import shutil
import subprocess
from pathlib import Path

MFA_ENV = "process2-mfa"
DICTIONARY = "english_us_arpa"
ACOUSTIC_MODEL = "english_us_arpa"


def build_corpus(audio_dir: Path, transcript_dir: Path, corpus_dir: Path):
    """MFA가 요구하는 {subject}/{utterance}.wav + {utterance}.lab 구조로 재구성."""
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

    # stdout/stderr 전체 로그 파일 저장 (실패 원인이 로그 중간에 위치하는 경우 존재,
    # 끝부분만 출력 시 누락 가능 — 특정 utterance ID grep 검색용 대비)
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
    """corpus 투입 utterance 중 TextGrid 미생성 건 탐지·보고.

    배경: MFA는 개별 utterance 정렬 실패 시에도 exit code 0으로 종료하는 경우 존재 —
    returncode 체크만으로는 미탐지. corpus 입력 목록과 TextGrid 출력 목록 직접 대조로 확인.
    """
    produced_stems = {p.stem for p in output_dir.rglob("*.TextGrid")}
    missing = sorted(set(stems_in_corpus) - produced_stems)

    if not missing:
        print(f"정렬 커버리지 확인: corpus {len(stems_in_corpus)}개 전부 TextGrid 생성됨")
        return missing

    print(f"[warn] TextGrid가 안 만들어진 utterance {len(missing)}개 (corpus {len(stems_in_corpus)}개 중):")
    log_text = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
    for stem in missing:
        # 로그 전체에서 해당 utterance ID가 언급된 줄만 찾아서 이유 추정에 활용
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
