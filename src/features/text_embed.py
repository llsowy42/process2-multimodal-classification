"""매니페스트 기반 텍스트 임베딩 추출.

- 입력: 참가자 ID, 과제, transcript_path
- 출력: outputs/features/text_features.parquet
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

MAX_LENGTH = 512


@torch.no_grad()
def extract_embedding(text: str, tokenizer, model, device):
    # 최대 토큰 길이 초과 여부 확인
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
    parser.add_argument("--manifest", default="data/processed/manifest.parquet")
    parser.add_argument("--transcript-dir", help="매니페스트 경로 필터링 기준 디렉터리")
    parser.add_argument(
        "--model-name",
        default="roberta-base",
        help="예: roberta-base 또는 answerdotai/ModernBERT-base",
    )
    parser.add_argument("--output", default="outputs/features/text_features.parquet")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    manifest = pd.read_parquet(args.manifest, columns=["subject_id", "task", "transcript_path"])
    if args.transcript_dir is not None:
        input_dir = Path(args.transcript_dir).resolve()
        manifest = manifest[manifest["transcript_path"].map(lambda path: Path(path).resolve().is_relative_to(input_dir))]
    if manifest.empty:
        raise RuntimeError("텍스트 임베딩 성공 0건: 매니페스트에 처리할 전사문이 없습니다.")

    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name).to(device).eval()

    rows = []
    seen_keys = set()
    failed = []
    truncated_count = 0
    for subject_id, task, file_path in manifest.itertuples(index=False, name=None):
        txt_path = Path(file_path)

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

    if not rows:
        raise RuntimeError(f"텍스트 임베딩 성공 0건: 전사문 {len(manifest)}건 처리 실패.")

    df = pd.DataFrame(rows)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    print(f"저장 완료: {out_path} ({df.shape[0]} rows, {df.shape[1]} cols)")
    print(f"입력 txt 파일 수: {len(manifest)}, 성공: {len(rows)}, 실패/스킵: {len(failed)}, 잘림: {truncated_count}")
    if failed:
        print("[warn] 실패한 (subject_id, task) 목록:")
        for subject_id, task, reason in failed:
            print(f"  - {subject_id}/{task}: {reason}")
    print("과제별 개수:")
    print(df["task"].value_counts().to_string() if not df.empty else "(없음)")


if __name__ == "__main__":
    main()