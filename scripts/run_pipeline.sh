#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate process2-ml

export HF_HUB_OFFLINE=1

echo "[1/12] ingest (manifest 생성 + 검증)"
python src/ingest.py

echo "[2/12] audio embedding"
python src/features/audio_embed.py --audio-dir data/raw

echo "[3/12] text embedding"
python src/features/text_embed.py --transcript-dir data/raw

echo "[4/12] MFA alignment (내부적으로 process2-mfa env를 conda run으로 호출)"
mkdir -p data/interim
textgrid_dir="$(mktemp -d data/interim/textgrids.XXXXXXXX)"
python src/align/run_mfa.py --audio-dir data/raw --transcript-dir data/raw --output-dir "$textgrid_dir"

echo "[5/12] fluency discrepancy features"
python src/features/fluency_diff.py --textgrid-dir "$textgrid_dir"

echo "[6/12] fluency clustering (SFT clustering/switching, PFT 음소클러스터링, intrusion/perseveration)"
python src/features/fluency_clustering.py

echo "[7/12] self-repair (CTD 자기수정, 로컬 LLM)"
python src/features/self_repair.py

echo "[8/12] circumlocution (CTD 우회적 표현, 로컬 LLM)"
python src/features/circumlocution.py

echo "[9/12] voice quality (jitter/shimmer/F0/HNR)"
python src/features/voice_quality.py

echo "[10/12] fuse features"
python src/fuse.py

echo "[11/12] PCA 차원축소 (audio/text 임베딩만, discrepancy/인구통계/음질은 원본 유지)"
python src/reduce_features.py

echo "[12/12] 공식 test 탐색 평가 (validation 분할 없음, class_weight='balanced' 고정)"

python src/models/train_evaluate.py \
  --exclude-hnr \
  --exclude-columns "vq_CTD_f0_mean,vq_CTD_f0_std" \
  --report-out outputs/reports/train_val_test_report.json

echo "완료. outputs/reports/train_val_test_report.json 확인"
