"""분류 모델 입력에서 제외할 컬럼 목록."""

NON_FEATURE_COLS = {
    "subject_id", "label", "mmse",
    "min_pause_sec",
    "sft_observed_duration", "pft_observed_duration",
    "sft_trailing_silence", "pft_trailing_silence",
    "sft_first_response_latency", "pft_first_response_latency",
    "sft_truncated_by", "pft_truncated_by",
    "gender", "age",
}
