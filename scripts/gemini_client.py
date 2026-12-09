"""Gemini 호출 공통 모듈 (문장 작성 전용: 프로필, 최종 답변, 평가용 선택).

키: .env의 GEMINI_API_KEY (출력·기록하지 않음), 모델: GEMINI_MODEL (기본 gemini-2.5-flash).
REST generateContent + 구조화 출력(responseSchema). temperature 0, thinking 끔(thinkingBudget 0).
응답은 data/interim/gemini_cache.jsonl 에 프롬프트 해시로 저장해 다시 돌릴 때 재사용한다.
가격 가정(gemini-2.5-flash 유료 등급): 입력 $0.30 / 1M, 출력 $2.50 / 1M 토큰.
"""
import hashlib
import json
import os
import random
import threading
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
CACHE = ROOT / "data/interim/gemini_cache.jsonl"
PRICE_IN, PRICE_OUT = 0.30 / 1e6, 2.50 / 1e6
RETRY = {408, 429, 500, 502, 503, 504}


class Gemini:
    def __init__(self, max_retries=6, timeout=120.0):
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise SystemExit("GEMINI_API_KEY 가 .env 에 없습니다.")
        self.model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        self.url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        self.http = httpx.Client(timeout=timeout, headers={"x-goog-api-key": key, "Content-Type": "application/json"})
        self.max_retries = max_retries
        self.usage = {"calls": 0, "cached": 0, "input": 0, "output": 0}
        self.lock = threading.Lock()
        self.cache = {}
        if CACHE.exists():
            for line in CACHE.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                self.cache[r["key"]] = r

    def cost(self):
        return self.usage["input"] * PRICE_IN + self.usage["output"] * PRICE_OUT

    def json(self, prompt, schema, system=None):
        """구조화 출력 한 번. (파싱된 dict, 이번 호출 usage) 반환."""
        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0, "responseMimeType": "application/json", "responseSchema": schema,
                                     "thinkingConfig": {"thinkingBudget": 0}}}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        key = hashlib.sha256(json.dumps([self.model, body], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        with self.lock:
            if key in self.cache:
                self.usage["cached"] += 1
                return self.cache[key]["out"], self.cache[key]["usage"]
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
            if r.status_code in RETRY and attempt < self.max_retries:
                time.sleep(min(60, 2 ** attempt) * (1 + random.random() * 0.25))
                continue
            raise RuntimeError(f"Gemini HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        um = data.get("usageMetadata", {})
        usage = {"input": um.get("promptTokenCount", 0),
                 "output": um.get("candidatesTokenCount", 0) + um.get("thoughtsTokenCount", 0)}
        out = json.loads(data["candidates"][0]["content"]["parts"][0]["text"])
        with self.lock:
            self.usage["calls"] += 1
            self.usage["input"] += usage["input"]
            self.usage["output"] += usage["output"]
            self.cache[key] = {"key": key, "model": self.model, "out": out, "usage": usage}
            with CACHE.open("a", encoding="utf-8") as f:
                f.write(json.dumps(self.cache[key], ensure_ascii=False) + "\n")
        return out, usage
