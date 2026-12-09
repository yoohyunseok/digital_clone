"""LLM 호출 공통 모듈 (문장 작성 전용: 프로필, 최종 답변, 평가용 선택).

백엔드: 환경변수 또는 .env의 LLM_BACKEND = gemini | local (기본 gemini)
  gemini  GEMINI_API_KEY (출력·기록하지 않음), GEMINI_MODEL. REST generateContent + responseSchema, thinking 끔.
          가격 가정(유료 등급): 입력 $0.30 / 1M, 출력 $2.50 / 1M. 무료 등급은 모델당 하루 20회.
  local   무료 로컬 LLM. OpenAI 호환 /v1/chat/completions + response_format json_schema.
          Ollama(LOCAL_LLM_URL 기본 http://localhost:11434/v1)와 llama.cpp server(http://localhost:8080/v1) 모두 된다.
          LOCAL_LLM_MODEL: 모델 이름 (예: qwen3:4b-instruct).
  groq    Groq 무료 호스팅 API (OpenAI 호환). GROQ_API_KEY (출력·기록하지 않음), GROQ_MODEL (기본 qwen/qwen3.8-27b).
          무료 등급은 분당 토큰(TPM, GROQ_TPM 기본 8000)이 한 요청 크기의 상한이기도 하다.
          → 요청 전 최근 60초 토큰 합 + 이번 예상 토큰이 TPM을 넘지 않게 기다리고, 429는 retry-after를 따른다.
          JSON은 json_object 모드 + 시스템 프롬프트의 스키마로 받고, <think> 블록이 오면 지운다.
공통: temperature 0, 구조화 JSON 출력. max_calls를 정하면 그 수를 넘는 실제 호출(캐시 제외)을 막는다.
GEMINI_MODEL이 404면 gemini-3.5-flash로 한 번 바꿔 다시 부른다 (gemini-2.5-flash는 새 사용자에게 막힘).
 응답은 data/interim/llm_cache.jsonl 에 (모델, 요청) 해시로 저장해 다시 쓴다.
"""
import hashlib
import json
import os
import random
import re
import threading
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
CACHE = ROOT / "data/interim/llm_cache.jsonl"
OLD_CACHE = ROOT / "data/interim/gemini_cache.jsonl"  # 이전 이름 (그대로 읽기만 함)
PRICE_IN, PRICE_OUT = 0.30 / 1e6, 2.50 / 1e6
RETRY = {408, 429, 500, 502, 503, 504}
FALLBACK_MODEL = "gemini-3.5-flash"


class _Base:
    price = (0.0, 0.0)

    def __init__(self, timeout, max_retries=6):
        self.timeout, self.max_retries = timeout, max_retries
        self.max_calls = None
        self.usage = {"calls": 0, "cached": 0, "input": 0, "output": 0}
        self.lock = threading.Lock()
        self.cache = {}
        for f in (OLD_CACHE, CACHE):
            if f.exists():
                for line in f.read_text(encoding="utf-8").splitlines():
                    r = json.loads(line)
                    self.cache[r["key"]] = r

    def cost(self):
        return self.usage["input"] * self.price[0] + self.usage["output"] * self.price[1]

    def _key(self, prompt, schema, system):
        body = self._body(prompt, schema, system)
        return body, hashlib.sha256(json.dumps([self.model, body], ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    def is_cached(self, prompt, schema, system=None):
        return self._key(prompt, schema, system)[1] in self.cache

    def json(self, prompt, schema, system=None):
        """구조화 출력 한 번. (파싱된 dict, 이번 호출 usage) 반환."""
        body, key = self._key(prompt, schema, system)
        with self.lock:
            if key in self.cache:
                self.usage["cached"] += 1
                return self.cache[key]["out"], self.cache[key]["usage"]
            if self.max_calls is not None and self.usage["calls"] >= self.max_calls:
                raise RuntimeError(f"--max-calls {self.max_calls} 에 도달해 멈춤 (이미 받은 응답은 캐시에 있음)")
        self._throttle(body)
        for attempt in range(self.max_retries + 1):
            try:
                r = self.http.post(self.url, content=json.dumps(body, ensure_ascii=False).encode("utf-8"))
            except httpx.TransportError:
                if attempt == self.max_retries:
                    raise
                time.sleep(min(60, 2 ** attempt))
                continue
            if r.status_code == 200:
                break
            if r.status_code == 404 and self._fallback():
                return self.json(prompt, schema, system)
            if r.status_code in RETRY and attempt < self.max_retries and not self._quota_exhausted(r):
                try:
                    wait = float(r.headers.get("retry-after"))
                except (TypeError, ValueError):
                    wait = min(60, 2 ** attempt) * (1 + random.random() * 0.25)
                time.sleep(wait)
                continue
            raise RuntimeError(f"{self.model} HTTP {r.status_code}: {r.text[:300]}")
        out, usage = self._parse(r.json())
        with self.lock:
            self.usage["calls"] += 1
            self.usage["input"] += usage["input"]
            self.usage["output"] += usage["output"]
            self.cache[key] = {"key": key, "model": self.model, "out": out, "usage": usage}
            with CACHE.open("a", encoding="utf-8") as f:
                f.write(json.dumps(self.cache[key], ensure_ascii=False) + "\n")
        return out, usage

    def _fallback(self):
        return False

    def _throttle(self, body):
        pass

    @staticmethod
    def _quota_exhausted(r):
        return r.status_code == 429 and "per day" in r.text  # 하루 한도는 기다려도 안 풀림


class Gemini(_Base):
    price = (PRICE_IN, PRICE_OUT)

    def __init__(self, timeout=120.0):
        super().__init__(timeout)
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise SystemExit("GEMINI_API_KEY 가 .env 에 없습니다.")
        self.model = os.environ.get("GEMINI_MODEL", FALLBACK_MODEL)
        self.url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        self.http = httpx.Client(timeout=timeout, headers={"x-goog-api-key": key, "Content-Type": "application/json"})

    def _fallback(self):
        if self.model == FALLBACK_MODEL:
            return False
        print(f"※ {self.model} 를 쓸 수 없어(404) {FALLBACK_MODEL} 로 바꿉니다. .env의 GEMINI_MODEL도 바꿔 주세요.", flush=True)
        self.model = FALLBACK_MODEL
        self.url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        return True

    def _body(self, prompt, schema, system):
        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0, "responseMimeType": "application/json", "responseSchema": schema,
                                     "thinkingConfig": {"thinkingBudget": 0}}}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        return body

    def _parse(self, data):
        um = data.get("usageMetadata", {})
        usage = {"input": um.get("promptTokenCount", 0),
                 "output": um.get("candidatesTokenCount", 0) + um.get("thoughtsTokenCount", 0)}
        return json.loads(data["candidates"][0]["content"]["parts"][0]["text"]), usage


class LocalLLM(_Base):
    """OpenAI 호환 로컬 서버 (Ollama / llama.cpp). 비용 0. CPU에서는 느리므로 timeout을 길게 둔다."""

    def __init__(self, timeout=1800.0):
        super().__init__(timeout, max_retries=2)
        self.model = os.environ.get("LOCAL_LLM_MODEL", "qwen3:4b-instruct")
        self.url = os.environ.get("LOCAL_LLM_URL", "http://localhost:11434/v1").rstrip("/") + "/chat/completions"
        self.http = httpx.Client(timeout=timeout, headers={"Content-Type": "application/json"})

    def _body(self, prompt, schema, system):
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        return {"model": self.model, "messages": msgs, "temperature": 0, "seed": 42,
                "response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": schema, "strict": True}}}

    def _parse(self, data):
        u = data.get("usage", {})
        return (json.loads(data["choices"][0]["message"]["content"]),
                {"input": u.get("prompt_tokens", 0), "output": u.get("completion_tokens", 0)})


TOKENS_PER_CHAR = 0.8  # 한국어 대략치 (예상용, 보수적으로 크게 잡음)


def est_tokens(text):
    return int(len(text) * TOKENS_PER_CHAR)


class Groq(LocalLLM):
    """Groq 무료 API. 요청마다 TPM 안에 들도록 기다린다."""

    def __init__(self, timeout=180.0):
        _Base.__init__(self, timeout, max_retries=8)
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise SystemExit("GROQ_API_KEY 가 .env 에 없습니다.")
        self.model = os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b")
        self.url = "https://api.groq.com/openai/v1/chat/completions"
        self.tpm = int(os.environ.get("GROQ_TPM", "8000"))
        self.max_out = 2500  # 호출하는 쪽이 바꿀 수 있음 (평가 선택은 작게)
        self.compact = True  # 프로필 입력을 줄여 TPM 안에 넣는다
        self.window = []  # (시각, 토큰)
        self.http = httpx.Client(timeout=timeout, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})

    def _body(self, prompt, schema, system):
        sys_text = ((system + "\n\n") if system else "") + (
            "반드시 아래 JSON 스키마에 맞는 JSON 객체 하나만 출력한다. 설명이나 생각 과정은 쓰지 않는다.\n"
            + json.dumps(schema, ensure_ascii=False))
        return {"model": self.model, "temperature": 0, "seed": 42, "max_completion_tokens": self.max_out,
                "messages": [{"role": "system", "content": sys_text}, {"role": "user", "content": prompt}],
                "response_format": {"type": "json_object"}}

    def request_tokens(self, body):
        return est_tokens(json.dumps(body["messages"], ensure_ascii=False)) + self.max_out

    def _throttle(self, body):
        need = self.request_tokens(body)
        if need > self.tpm:
            raise RuntimeError(f"요청이 너무 크다: 예상 {need} 토큰 > TPM {self.tpm}. 묶음 크기를 줄여라.")
        while True:
            now = time.time()
            self.window = [(t, n) for t, n in self.window if now - t < 60]
            if sum(n for _, n in self.window) + need <= self.tpm:
                self.window.append((now, need))
                return
            time.sleep(max(1.0, 60 - (now - self.window[0][0])))

    def _parse(self, data):
        u = data.get("usage", {})
        text = data["choices"][0]["message"]["content"]
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        text = text[text.find("{"): text.rfind("}") + 1]
        return json.loads(text), {"input": u.get("prompt_tokens", 0), "output": u.get("completion_tokens", 0)}


def get_llm(backend=None):
    backend = (backend or os.environ.get("LLM_BACKEND", "gemini")).lower()
    if backend == "gemini":
        return Gemini()
    if backend == "local":
        return LocalLLM()
    if backend == "groq":
        return Groq()
    raise SystemExit(f"LLM_BACKEND는 gemini, local, groq 중 하나: {backend}")
