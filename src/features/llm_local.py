"""로컬 LLM 로드, JSON 응답 생성 및 검증된 응답 캐시 관리."""

import hashlib
import json
from pathlib import Path
from typing import Callable, Optional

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
    """모델 이름·사용자 프롬프트 기반 캐시 식별 해시 생성."""
    digest = hashlib.sha256(f"{model_name}\n{user_prompt}".encode("utf-8")).hexdigest()
    return digest[:12]


def _cache_path(cache_dir: Path, subject_id: str, task: str, prompt_version: str, content_hash: str) -> Path:
    key = f"{subject_id}__{task}__{prompt_version}__{content_hash}"
    return cache_dir / f"{key}.json"


def _log_parse_failure(cache_dir: Path, subject_id, task, reason: str) -> None:
    """참가자 ID, 과제 및 응답 실패 사유 기록."""
    with (cache_dir / "_parse_failures.log").open("a", encoding="utf-8") as log:
        log.write(f"[{subject_id}/{task}] {reason}\n")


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
    validate: Optional[Callable[[dict], bool]] = None,
    sanitize: Optional[Callable[[dict], dict]] = None,
) -> Optional[dict]:
    """JSON 응답 필터링·스키마 검증·캐시 정리."""
    cache_file = None
    content_hash = _content_hash(model_name, user_prompt)
    if cache_dir is not None and subject_id is not None and task is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = _cache_path(cache_dir, subject_id, task, prompt_version, content_hash)
        if cache_file.exists() and not overwrite_cache:
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                cached = None
            original = cached
            if isinstance(cached, dict) and cache_allowed_keys is not None:
                cached = {k: v for k, v in cached.items() if k in cache_allowed_keys}
            if isinstance(cached, dict) and cached and (validate is None or validate(cached)):
                if sanitize is not None:
                    cached = sanitize(cached)
                    if cached != original:
                        cache_file.write_text(json.dumps(cached, ensure_ascii=False, indent=2), encoding="utf-8")
                return cached
            print(f"[llm_local] {subject_id}/{task}: 캐시 응답 무효, 재생성")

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
    completion = tokenizer.decode(
        output_ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True
    )
    end_reason = "생성 토큰 한도 도달" if n_generated >= max_new_tokens else "생성 종료"
    if debug:
        print(f"[llm_local][DEBUG] {n_generated}토큰, {end_reason}")

    parsed = _extract_json(completion)
    if isinstance(parsed, dict) and cache_allowed_keys is not None:
        parsed = {k: v for k, v in parsed.items() if k in cache_allowed_keys}

    reason = None
    if not isinstance(parsed, dict):
        reason = f"JSON 파싱 실패 ({n_generated}토큰, {end_reason})"
    elif validate is not None and not validate(parsed):
        reason = "응답 스키마 불일치"

    if reason is not None:
        print(f"[llm_local] {subject_id}/{task}: {reason}")
        if cache_file is not None:
            _log_parse_failure(cache_dir, subject_id, task, reason)
        return None

    if sanitize is not None:
        parsed = sanitize(parsed)
    if cache_file is not None:
        cache_file.write_text(json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8")

    return parsed
