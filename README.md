# PROCESS-2 음성·텍스트 기반 인지 상태 분류

- PROCESS-2 음성 과제의 녹음·전사문에서 참가자별 특징 추출
- LightGBM 기반 HC(정상군)·MCI(경도인지장애)·Dementia(치매) 분류

## 특징 구성

| 특징 | 추출 방법 |
| --- | --- |
| 음성 임베딩 | HuBERT 기반 평균 풀링 |
| 텍스트 임베딩 | RoBERTa 기반 평균 풀링 |
| 유창성 타이밍 | Montreal Forced Aligner(MFA) 기반 발화 속도·휴지 지표 및 SFT·PFT 간 차이 계산 |
| 유창성 구조 | SFT 의미 군집·전환, PFT 음소 군집, 침입·반복 지표 추출 |
| CTD 자기수정·우회 표현 | 로컬 Llama 3.1 8B Instruct 기반 특징 추출 |
| CTD 음질 | Praat 기반 jitter·shimmer·F0·HNR 계산 |

## 환경 설정

- **실행 환경** — Linux 또는 Windows의 WSL2(Ubuntu), Bash 및 Conda
- **Windows 환경 설정** — WSL2 내부에서 Conda 환경 생성 및 아래 명령 실행
- **메인 환경** — Python 3.11, CUDA 12.8용 PyTorch, Transformers, pandas, PyArrow, scikit-learn, LightGBM, librosa, TextGrid, Praat ParSelmouth
- **정렬 환경** — MFA 3.4.2 및 `english_us_arpa` 음향 모델·발음 사전
- **라이브러리 버전** — [의존성 목록](config/requirements-ml.txt) 참조
- **실행 옵션** — 각 모듈의 CLI 인자 사용. `config/pipeline.yaml`은 참고용 설정

```bash
conda create -n process2-ml python=3.11
conda activate process2-ml
python -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r config/requirements-ml.txt

conda create -n process2-mfa -c conda-forge montreal-forced-aligner=3.4.2
conda run -n process2-mfa mfa model download acoustic english_us_arpa
conda run -n process2-mfa mfa model download dictionary english_us_arpa
```

### 최초 모델 다운로드

- Hugging Face 온라인 접속 및 Llama 모델 접근 권한 필요
- 전체 실행 시 Hugging Face 오프라인 모드 및 로컬 모델 캐시 사용

```bash
conda activate process2-ml
unset HF_HUB_OFFLINE
hf auth login
hf download facebook/hubert-large-ll60k
hf download roberta-base
hf download meta-llama/Llama-3.1-8B-Instruct
```

## 데이터셋

- **SFT** — 의미 유창성 과제
- **PFT** — 음소 유창성 과제
- **CTD** — Cookie Theft 그림 설명 과제
- **메타데이터 필수 컬럼** — `IDs`, `diagnosis`, `age`, `gender`, `MMSE`, `Split`
- **허용값** — `diagnosis`: `HC`, `MCI`, `Dementia`. `Split`: `train`, `test`
- **입력 검증** — 참가자별 SFT·PFT·CTD 각 1쌍의 WAV·TXT 준비, 파일명과 참가자 ID 일치 확인, 참가자 중복 및 분할 검증
- **데이터 사용 유의사항** — 저장소 내 원본 데이터 미포함, PROCESS-2 이용 조건에 따른 원본 및 파생 산출물 관리

```text
data/raw/
├── metadata.csv
└── PROCESS-2_rec__001/
    ├── PROCESS-2_rec__001__SFT.wav
    ├── PROCESS-2_rec__001__SFT.txt
    ├── PROCESS-2_rec__001__PFT.wav
    ├── PROCESS-2_rec__001__PFT.txt
    ├── PROCESS-2_rec__001__CTD.wav
    └── PROCESS-2_rec__001__CTD.txt
```

## 전체 실행

- 저장소 루트에서 실행
- 스크립트 내부의 메인 환경 활성화 및 정렬 환경 호출

```bash
bash scripts/run_pipeline.sh
```

## 모듈별 실행 예시

- 저장소 루트 및 동일한 Bash 세션에서 번호 순서대로 실행
- 음성·텍스트 임베딩의 입력은 매니페스트의 `audio_path`·`transcript_path`로 제한
- 텍스트 임베딩 성공 0건 시 저장 전 오류 종료, 부분 실패 시 성공분 저장

```bash
conda activate process2-ml
export HF_HUB_OFFLINE=1

# 1. 입력 검증 및 매니페스트 생성
python src/ingest.py

# 2. 음성 임베딩 추출
python src/features/audio_embed.py --audio-dir data/raw

# 3. 텍스트 임베딩 추출
python src/features/text_embed.py --transcript-dir data/raw

# 4. MFA 정렬 및 실행별 TextGrid 저장
mkdir -p data/interim
textgrid_dir="$(mktemp -d data/interim/textgrids.XXXXXXXX)"
python src/align/run_mfa.py --audio-dir data/raw --transcript-dir data/raw --output-dir "$textgrid_dir"

# 5. 발화 속도·휴지 차이 계산
python src/features/fluency_diff.py --textgrid-dir "$textgrid_dir"

# 6. 유창성 군집·전환 특징 추출
python src/features/fluency_clustering.py

# 7. CTD 자기수정 특징 추출
python src/features/self_repair.py

# 8. CTD 우회 표현 특징 추출
python src/features/circumlocution.py

# 9. CTD 음질 특징 추출
python src/features/voice_quality.py

# 10. 참가자 단위 특징 병합 및 공식 분할 적용
python src/fuse.py

# 11. 임베딩 PCA 및 유창성 차이 재표준화
python src/reduce_features.py

# 12. LightGBM 학습 및 공식 test 탐색 평가
python src/models/train_evaluate.py \
  --exclude-hnr \
  --exclude-columns "vq_CTD_f0_mean,vq_CTD_f0_std" \
  --report-out outputs/reports/train_val_test_report.json
```

## 평가 및 산출물

- 학습 데이터 기준 임베딩 결측값 대체·PCA·유창성 차이 재표준화
- 공식 train 분할 기반 LightGBM 학습 및 클래스 균형 가중치 적용
- 공식 test 분할의 macro-F1·UAR·정확도·혼동행렬 기록
- 평가 결과 해석 범위 — 탐색 평가(`exploratory`)

| 경로 | 산출물 |
| --- | --- |
| `data/processed/manifest.parquet` | 참가자·과제별 입력 경로와 메타데이터 |
| `data/interim/textgrids.*/` | 실행별 MFA 정렬 결과 |
| `outputs/features/` | 모듈별 특징 Parquet 및 LLM 응답 캐시 |
| `data/processed/` | 통합 특징 및 PCA 전후의 학습·평가용 Parquet |
| `outputs/models/classifier_val_selected.txt` | 학습된 LightGBM 모델 |
| `outputs/reports/pca_report.json` | 임베딩별 PCA 요약 |
| `outputs/reports/train_val_test_report.json` | 분류 평가 결과 |
