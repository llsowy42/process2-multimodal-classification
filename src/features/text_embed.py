"""Stage 2b — 텍스트 브랜치: RoBERTa/ModernBERT(frozen)로 task별 mean-pool 임베딩 추출

입력: data/raw/transcripts/{subject_id}_{task}.txt (수동 검증 전사문)
출력: outputs/features/text_features.parquet [subject_id, task, dim_0..dim_N]

사용법:
    python src/features/text_embed.py --model-name roberta-base
    python src/features/text_embed.py --model-name answerdotai/ModernBERT-base
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

FILENAME_RE = re.compile(r"^(?P<subject_id>.+)__(?P<task>[^_]+)\.txt$")
VALID_TASKS = {"SFT", "PFT", "CTD"}
MAX_LENGTH = 512


def parse_filename(path: Path):
    m = FILENAME_RE.match(path.name)
    if not m:
        raise ValueError(f"파일명 패턴({{subject_id}}__{{task}}.txt) 불일치: {path.name}")
    subject_id, task = m.group("subject_id"), m.group("task")
    if task not in VALID_TASKS:
        raise ValueError(
            f"{path.name}: task 값 '{task}'이 예상 범주({sorted(VALID_TASKS)}) 밖입니다. "
            "파일명 오타이거나 새로운 task가 섞여있을 수 있습니다."
        )
    return subject_id, task


@torch.no_grad()
def extract_embedding(text: str, tokenizer, model, device):
    # 잘림 여부 사전 확인 (truncation=True의 묵묵한 뒷부분 절삭 방지)
    full_len = len(tokenizer(text, truncation=False)["input_ids"])
    truncated = full_len > MAX_LENGTH

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    outputs = model(**inputs)
    hidden = outputs.last_hidden_state.squeeze(0)  # [T, D]
    mask = inputs["attention_mask"].squeeze(0).unsqueeze(-1).float()  # [T, 1]
    summed = (hidden * mask).sum(dim=0)
    count = mask.sum(dim=0).clamp(min=1)
    return (summed / count).cpu().numpy(), truncated, full_len


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--transcript-dir", default="data/raw/")
    parser.add_argument(
        "--model-name",
        default="roberta-base",
        help="예: roberta-base 또는 answerdotai/ModernBERT-base",
    )
    parser.add_argument("--output", default="outputs/features/text_features.parquet")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    transcript_dir = Path(args.transcript_dir)
    txt_files = sorted(transcript_dir.rglob("*.txt"))  # subject별 하위 폴더까지 재귀 탐색
    if not txt_files:
        raise FileNotFoundError(f"{transcript_dir}에 .txt 파일이 없습니다")

    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name).to(device).eval()

    rows = []
    seen_keys = set()
    failed = []
    truncated_count = 0
    for txt_path in txt_files:
        subject_id, task = parse_filename(txt_path)

        key = (subject_id, task)
        if key in seen_keys:
            raise ValueError(
                f"(subject_id, task) 중복: {subject_id}/{task} -> {txt_path} "
                "(같은 조합이 여러 폴더/경로에 존재하는 것으로 보임)"
            )
        seen_keys.add(key)

        try:
            text = txt_path.read_text(encoding="utf-8").strip()
            if not text:
                print(f"[warn] {subject_id}/{task}: 전사문이 비어있음 -> 이 파일 스킵")
                failed.append((subject_id, task, "empty transcript"))
                continue

            emb, truncated, full_len = extract_embedding(text, tokenizer, model, device)
            if truncated:
                truncated_count += 1
                print(f"[warn] {subject_id}/{task}: 토큰 길이 {full_len} > {MAX_LENGTH} -> 뒷부분 잘림")
        except Exception as e:
            print(f"[warn] {subject_id}/{task}: 텍스트 처리 실패({type(e).__name__}: {e}) -> 이 파일 스킵")
            failed.append((subject_id, task, str(e)))
            continue

        if not np.all(np.isfinite(emb)):
            print(f"[warn] {subject_id}/{task}: 임베딩에 NaN/Inf 포함 -> 이 파일 스킵")
            failed.append((subject_id, task, "NaN/Inf embedding"))
            continue

        row = {"subject_id": subject_id, "task": task}
        row.update({f"dim_{i}": v for i, v in enumerate(emb)})
        rows.append(row)
        print(f"[text] {subject_id}/{task} -> dim={emb.shape[0]}")

    df = pd.DataFrame(rows)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    print(f"저장 완료: {out_path} ({df.shape[0]} rows, {df.shape[1]} cols)")
    print(f"입력 txt 파일 수: {len(txt_files)}, 성공: {len(rows)}, 실패/스킵: {len(failed)}, 잘림: {truncated_count}")
    if failed:
        print("[warn] 실패한 (subject_id, task) 목록:")
        for subject_id, task, reason in failed:
            print(f"  - {subject_id}/{task}: {reason}")
    print("과제별 개수:")
    print(df["task"].value_counts().to_string() if not df.empty else "(없음)")


if __name__ == "__main__":
    main()