"""Stage 2a — 음성 브랜치: HuBERT/WavLM(frozen)으로 task별 mean-pool 임베딩 추출

입력: data/raw/{subject_id}__{task}.wav
출력: outputs/features/audio_features.parquet [subject_id, task, dim_0..dim_N]

사용법:
    python src/features/audio_embed.py --model-name facebook/hubert-large-ll60k
    python src/features/audio_embed.py --model-name microsoft/wavlm-large
"""

import argparse
import re
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, AutoModel

FILENAME_RE = re.compile(r"^(?P<subject_id>.+)__(?P<task>[^_]+)\.wav$")
TARGET_SR = 16000
VALID_TASKS = {"SFT", "PFT", "CTD"}


def parse_filename(path: Path):
    m = FILENAME_RE.match(path.name)
    if not m:
        raise ValueError(f"파일명 패턴({{subject_id}}__{{task}}.wav) 불일치: {path.name}")
    subject_id, task = m.group("subject_id"), m.group("task")
    if task not in VALID_TASKS:
        raise ValueError(
            f"{path.name}: task 값 '{task}'이 예상 범주({sorted(VALID_TASKS)}) 밖입니다. "
            "파일명 오타이거나 새로운 task가 섞여있을 수 있습니다."
        )
    return subject_id, task


def load_audio(path: Path) -> np.ndarray:
    wav, sr = sf.read(str(path))
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != TARGET_SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=TARGET_SR)
    return wav.astype(np.float32)


@torch.no_grad()
def extract_embedding(wav: np.ndarray, feature_extractor, model, device) -> np.ndarray:
    inputs = feature_extractor(wav, sampling_rate=TARGET_SR, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    outputs = model(**inputs)
    hidden = outputs.last_hidden_state.squeeze(0)  # [T, D]
    return hidden.mean(dim=0).cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio-dir", default="data/raw/")
    parser.add_argument(
        "--model-name",
        default="facebook/hubert-large-ll60k",
    )
    parser.add_argument("--output", default="outputs/features/audio_features.parquet")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    audio_dir = Path(args.audio_dir)
    wav_files = sorted(audio_dir.rglob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"{audio_dir}에 .wav 파일이 없습니다")

    device = torch.device(args.device)
    feature_extractor = AutoFeatureExtractor.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name).to(device).eval()
    cpu_model = None  # OOM 나는 파일만 CPU로 재시도할 때 필요시 생성

    rows = []
    seen_keys = set()
    failed = []
    for wav_path in wav_files:
        subject_id, task = parse_filename(wav_path)

        key = (subject_id, task)
        if key in seen_keys:
            raise ValueError(
                f"(subject_id, task) 중복: {subject_id}/{task} -> {wav_path}"
            )
        seen_keys.add(key)

        # 1. 오디오 로드 따로 처리
        try:
            wav = load_audio(wav_path)

        except Exception as e:
            print(
                f"[warn] {subject_id}/{task}: "
                f"오디오 로드 실패({type(e).__name__}: {e})"
            )
            failed.append(
                (subject_id, task, f"audio load: {e}")
            )
            continue

        # 2. 모델 inference 따로 처리
        try:
            emb = extract_embedding(
                wav,
                feature_extractor,
                model,
                device,
            )

        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()

            print(
                f"[warn] {subject_id}/{task}: "
                "GPU 메모리 부족 -> CPU로 재시도"
            )

            try:
                if cpu_model is None:
                    cpu_model = (
                        AutoModel
                        .from_pretrained(args.model_name)
                        .to("cpu")
                        .eval()
                    )

                emb = extract_embedding(
                    wav,
                    feature_extractor,
                    cpu_model,
                    torch.device("cpu"),
                )

            except Exception as e:
                failed.append(
                    (subject_id, task, f"CPU inference: {e}")
                )
                continue

        except Exception as e:
            print(
                f"[warn] {subject_id}/{task}: "
                f"임베딩 추출 실패({type(e).__name__}: {e})"
            )
            failed.append(
                (subject_id, task, f"inference: {e}")
            )
            continue

        if not np.all(np.isfinite(emb)):
            print(
                f"[warn] {subject_id}/{task}: "
                "임베딩에 NaN/Inf 포함"
            )
            failed.append(
                (subject_id, task, "NaN/Inf embedding")
            )
            continue

        row = {
            "subject_id": subject_id,
            "task": task,
        }

        row.update({
            f"dim_{i}": v
            for i, v in enumerate(emb)
        })

        rows.append(row)

        print(
            f"[audio] {subject_id}/{task} "
            f"-> dim={emb.shape[0]}"
        )

    if not rows:
        raise RuntimeError(
            "성공적으로 추출된 audio embedding이 없습니다."
        )

    df = pd.DataFrame(rows)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    print(f"저장 완료: {out_path} ({df.shape[0]} rows, {df.shape[1]} cols)")
    print(f"입력 wav 파일 수: {len(wav_files)}, 성공: {len(rows)}, 실패/스킵: {len(failed)}")
    if failed:
        print("[warn] 실패한 (subject_id, task) 목록:")
        for subject_id, task, reason in failed:
            print(f"  - {subject_id}/{task}: {reason}")
    print("과제별 개수:")
    print(df["task"].value_counts().to_string() if not df.empty else "(없음)")

    if failed:
        failed_df = pd.DataFrame(
            failed,
            columns=[
                "subject_id",
                "task",
                "reason",
            ],
        )

        failed_path = out_path.parent / "audio_failed.csv"

        failed_df.to_csv(
            failed_path,
            index=False,
        )

        print(
            f"[warn] 실패 목록 저장: {failed_path}"
        )

if __name__ == "__main__":
    main()