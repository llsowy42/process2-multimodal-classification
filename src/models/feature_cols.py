"""train_val_test_eval_exp.py / train_val_test_eval.py / tune_classifier.py 공용 — feature로 쓰지 않는 컬럼.

subject_id/label/mmse는 식별자·타겟·임상 점수. 나머지는 QA 진단 컬럼,
인구통계(gender/age) shortcut 방지용으로 제외.
"""

NON_FEATURE_COLS = {
    "subject_id", "label", "mmse",
    "min_pause_sec",
    "sft_observed_duration", "pft_observed_duration",
    "sft_trailing_silence", "pft_trailing_silence",
    "sft_first_response_latency", "pft_first_response_latency",
    "sft_truncated_by", "pft_truncated_by",
    "gender", "age",
}
