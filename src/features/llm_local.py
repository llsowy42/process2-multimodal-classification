"""로컬 LLM 로드 및 구조화(JSON) 응답 생성 — self_repair.py/circumlocution.py 공용.

- 로드: 4bit 양자화 우선 시도, 실패 시 bf16 + device_map=auto로 폴백
- 생성: 캐시 지원(subject/task/prompt_version 단위), JSON 파싱 실패 시 None 반환(캐시 미기록)
  — 호출부에서 실패를 "0"이 아닌 결측으로 구분 처리해야 함
"""

import hashlib
import json
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_MODEL = None
_TOKENIZER = None
_MODEL_NAME = None


def load_model(model_name: str = "meta-llama/Llama-3.1-8B-Instruct", load_in_4bit: bool = True):
    """싱글톤 로드, 동일 모델 로드 상태 시 재사용."""
    global _MODEL, _TOKENIZER, _MODEL_NAME
    if _MODEL is not None and _MODEL_NAME == model_name:
        return _TOKENIZER, _MODEL

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = None
    if load_in_4bit:
        try:
            from transformers import BitsAndBytesConfig
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_name, quantization_config=bnb_config, device_map="auto",
            )
            print(f"[llm_local] {model_name} 4bit 양자화 로드 성공")
        except Exception as e:
            print(
                f"[llm_local] 4bit 로드 실패({type(e).__name__}) -> bf16 + device_map=auto로 폴백 "
                "(RTX 50xx/Blackwell에서 bitsandbytes 커널이 아직 없을 수 있음)"
            )

    if model is None:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, device_map="auto",
        )
        print(f"[llm_local] {model_name} bf16 로드 성공")

    model.eval()
    _MODEL, _TOKENIZER, _MODEL_NAME = model, tokenizer, model_name
    return tokenizer, model


def _extract_json(text: str) -> Optional[dict]:
    """모델 출력의 첫 '{'~마지막 '}' 구간 파싱, 실패 시 None."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    candidate = text[start:end + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return None


def _content_hash(model_name: str, user_prompt: str) -> str:
    """모델/전사문(user_prompt)이 바뀌면 캐시가 자동으로 무효화되도록 하는 짧은 해시.
    subject_id/task/prompt_version만으로는 전사문 수정이나 --model 변경을 구분 못함."""
    digest = hashlib.sha256(f"{model_name}\n{user_prompt}".encode("utf-8")).hexdigest()
    return digest[:12]


def _cache_path(cache_dir: Path, subject_id: str, task: str, prompt_version: str, content_hash: str) -> Path:
    key = f"{subject_id}__{task}__{prompt_version}__{content_hash}"
    return cache_dir / f"{key}.json"


def _log_parse_failure(cache_dir: Path, subject_id, task, reason: str, completion: str) -> None:
    """파싱 실패 시 원본 응답을 로그 파일에 추가 기록 (재현/원인 분석용).

    completion은 모델이 지시를 어겼을 경우 전사문 파생 내용을 포함할 수 있음 —
    cache_dir(outputs/features/.cache/ 하위, .gitignore 대상)에만 기록, 커밋 금지."""
    log_path = cache_dir / "_parse_failures.log"
    entry = (
        f"[{subject_id}/{task}] {reason}\n"
        f"completion: {completion!r}\n"
        f"{'-' * 60}\n"
    )
    with log_path.open("a", encoding="utf-8") as f:
        f.write(entry)


def generate_json(
    system_prompt: str,
    user_prompt: str,
    model_name: str = "meta-llama/Llama-3.1-8B-Instruct",
    max_new_tokens: int = 1024,
    load_in_4bit: bool = True,
    cache_dir: Optional[Path] = None,
    subject_id: Optional[str] = None,
    task: Optional[str] = None,
    prompt_version: str = "v1",
    overwrite_cache: bool = False,
    debug: bool = False,
    no_repeat_ngram_size: Optional[int] = None,
    cache_allowed_keys: Optional[set] = None,
) -> Optional[dict]:
    """구조화(JSON) LLM 응답 생성. 캐시 존재 시 재사용, 파싱 실패 시 None 반환(캐시 미기록,
    다음 실행에서 자동 재시도).

    no_repeat_ngram_size: 기본 None(비활성, 기존 동작 유지). 호출부가 명시적으로 값을
    넘길 때만 적용 — 그리디 디코딩이 동일 n-gram을 무한 반복하는 경우를 차단하는
    용도지만, 출력 스키마가 반복 구조(예: 다수 항목의 공통 키)를 요구하는 프롬프트에는
    부적합할 수 있어 프롬프트별로 선택적으로만 켠다.

    cache_allowed_keys: 지정하면 모델 응답의 이 키들만 캐시/반환값에 남긴다. 모델이
    지시를 어기고 전사문 파생 내용을 추가 필드에 담아 돌려줘도 저장되지 않게 하는
    용도 — 호출부가 기대하는 키 집합을 명시적으로 넘겨야 함."""
    cache_file = None
    content_hash = _content_hash(model_name, user_prompt)
    if cache_dir is not None and subject_id is not None and task is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = _cache_path(cache_dir, subject_id, task, prompt_version, content_hash)
        if cache_file.exists() and not overwrite_cache:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            # {}: 과거 버전이 파싱 실패를 캐싱한 흔적 — 무효 처리 후 재생성
            if cached != {}:
                if cache_allowed_keys is not None:
                    cached = {k: v for k, v in cached.items() if k in cache_allowed_keys}
                return cached
            print(f"[llm_local] {subject_id}/{task}: 캐시가 과거 파싱 실패 결과({{}}) -> 재생성")

    tokenizer, model = load_model(model_name, load_in_4bit)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt",
    ).to(model.device)

    generate_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=False,  # 재현성 위해 그리디 디코딩
        pad_token_id=tokenizer.eos_token_id,
    )
    if no_repeat_ngram_size is not None:
        generate_kwargs["no_repeat_ngram_size"] = no_repeat_ngram_size

    with torch.no_grad():
        output_ids = model.generate(**inputs, **generate_kwargs)
    n_generated = output_ids.shape[-1] - inputs["input_ids"].shape[-1]
    # 구분 대상: EOS 자연 종료 vs max_new_tokens 도달 강제 종료
    # 강제 종료 시 JSON 미완성 절삭 가능성 — 파싱 실패의 주요 원인
    was_truncated = n_generated >= max_new_tokens
    completion = tokenizer.decode(
        output_ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True
    )

    parsed = _extract_json(completion)
    if parsed is None:
        reason = (
            f"max_new_tokens({max_new_tokens})까지 꽉 채워 생성 -> 잘렸을 가능성 높음"
            if was_truncated else
            f"{n_generated}토큰 생성 후 EOS로 자연 종료 -> 길이초과는 아님, 형식/잡담 문제로 추정"
        )
        print(f"[llm_local] JSON 파싱 실패 ({subject_id}/{task}, {reason}) -> None 반환(캐시 미기록)")
        if cache_dir is not None:
            _log_parse_failure(cache_dir, subject_id, task, reason, completion)
        if debug:
            print(
                "[llm_local][DEBUG] 원본 모델 응답 (주의: 모델이 지시를 안 따랐을 경우 "
                "전사문 파생 내용이 포함될 수 있음, --debug는 로컬 트러블슈팅에만 쓸 것):"
            )
            print(repr(completion))
        return None

    if cache_allowed_keys is not None:
        parsed = {k: v for k, v in parsed.items() if k in cache_allowed_keys}

    if cache_file is not None:
        cache_file.write_text(json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8")

    return parsed