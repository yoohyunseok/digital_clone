"""Jev(TypeSafe System One) 호출 공통 모듈.

요청/응답 형식 근거 (2026-11-24 확인):
  - POST https://api.typesafe.ai/v1/systemone, Authorization: Bearer <key>   (docs.typesafe.ai/api/system-one.md)
  - body: {model, state, questions{name: {type, instructions, criteria}}}
  - score 응답: probabilities {"0".."4"}, choice 응답: probabilities {option: p}
  - usage: {input_tokens, output_tokens}; 입력 $0.042 / 1M 토큰, 출력 무료 (docs.typesafe.ai/models.md)
  - 429/529는 지수 백오프로 재시도 (docs.typesafe.ai/api/errors.md)

키: 환경변수 TYPESAFE_API_KEY (없으면 프로젝트 루트 .env에서 읽음). 코드·파일에 기록하지 않음.
키가 없으면 같은 입출력 형식의 stub 응답을 돌려주고 model="STUB"로 표시한다.
"""
import hashlib
import json
import os
import random
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

URL = "https://api.typesafe.ai/v1/systemone"
MODEL = "jev-1.13.0"
PRICE_PER_INPUT_TOKEN = 0.042 / 1_000_000
RETRY_STATUS = {408, 429, 500, 502, 503, 504, 529}
TASK = "두 선택지의 관계 평가"

# ---- 프롬프트 ----
# v0: 발표자료(10쪽) 문구 그대로. direction criteria는 자료에 비어 있어 v1과 같은 초안을 씀.
# v1: 문서 권고("정도가 아니라 상황을 묘사", "각 단계는 따로 평가됨")에 맞춘 설명형 단계.
RELEVANCE = {
    "v0": {
        "instructions": "판단 기준을 공유하는 정도",
        "criteria": ["없음", "주제만", "일부", "중요", "동일"],
    },
    "v1": {
        "instructions": (
            "left와 right는 서로 다른 질문에서 한 사람이 고를 수 있는 선택지(focal_option)다. "
            "두 선택을 결정하는 판단 기준, 즉 그 선택이 무엇을 우선하는지를 두 선택이 얼마나 공유하는가?"
        ),
        "criteria": [
            "없음: 두 선택은 서로 무관한 판단 기준에 따라 결정된다.",
            "주제만: 두 선택은 비슷한 주제나 상황을 다루지만, 선택을 가르는 판단 기준은 서로 다르다.",
            "일부: 두 선택의 판단 기준이 일부 겹치지만, 각 선택에서 중심이 되는 기준은 다르다.",
            "중요: 한 선택에서 중심이 되는 판단 기준이 다른 선택에서도 중심이 되는 판단 기준이다.",
            "동일: 두 선택은 사실상 같은 판단 기준 하나로 결정된다.",
        ],
    },
    # v2: v1 검증에서 반대 방향 쌍의 relevance가 낮게 나와(“우선하는 게 다르면 공유 아님”으로 읽힘),
    #     relevance를 '같은 판단 축 위에 있는가(같은 쪽/반대쪽 무관)'로 바꿈.
    "v2": {
        "instructions": (
            "left와 right는 서로 다른 질문에서 한 사람이 고를 수 있는 선택지(focal_option)이고, "
            "other_options는 각 질문의 다른 선택지다. 두 선택이 같은 판단 축 위에 놓여 있는가? "
            "판단 축은 선택을 가르는 기준의 양 끝(예: 계획 ↔ 즉흥, 절약 ↔ 소비, 혼자 ↔ 함께)을 말한다. "
            "두 선택이 그 축에서 같은 쪽을 택했는지 반대쪽을 택했는지는 따지지 않는다."
        ),
        "criteria": [
            "없음: 두 선택을 가르는 판단 축이 서로 무관하다.",
            "주제만: 두 선택은 비슷한 주제나 상황을 다루지만, 선택을 가르는 판단 축은 서로 다르다.",
            "일부: 두 선택을 가르는 판단 축이 일부 겹치지만, 각 선택에서 중심이 되는 축은 다르다.",
            "중요: 한 선택을 가르는 중심 판단 축이 다른 선택에서도 중심 판단 축이다. 두 선택은 그 축에서 같은 쪽일 수도 반대쪽일 수도 있다.",
            "동일: 두 선택은 사실상 같은 판단 축 하나로 결정된다. 두 선택은 그 축에서 같은 쪽일 수도 반대쪽일 수도 있다.",
        ],
    },
}
DIRECTION_CRITERIA = {
    "SAME": "공유하는 판단 기준에서 두 선택이 같은 쪽을 택한다. 한쪽을 고른 사람은 다른 쪽도 고를 가능성이 높다.",
    "OPPOSITE": "공유하는 판단 기준에서 두 선택이 반대쪽을 택한다. 한쪽을 고른 사람은 다른 쪽을 고를 가능성이 낮다.",
    "MIXED": "두 선택이 여러 판단 기준을 공유하는데, 어떤 기준에서는 같은 쪽이고 다른 기준에서는 반대쪽이다.",
    "UNCLEAR": "두 선택이 공유하는 판단 기준이 없거나, 같은 쪽인지 반대쪽인지 판단할 수 없다.",
}
DIRECTION = {
    "v0": {"instructions": "공유 기준에서 두 선택의 방향", "criteria": DIRECTION_CRITERIA},
    "v1": {
        "instructions": "두 선택이 공유하는 판단 기준 위에서, left의 선택과 right의 선택은 같은 방향인가 반대 방향인가?",
        "criteria": DIRECTION_CRITERIA,
    },
    "v2": {
        "instructions": "두 선택이 공유하는 판단 축 위에서, left의 선택과 right의 선택은 같은 쪽인가 반대쪽인가?",
        "criteria": {
            "SAME": "공유하는 판단 축에서 두 선택이 같은 쪽을 택한다. 한쪽을 고른 사람은 다른 쪽도 고를 가능성이 높다.",
            "OPPOSITE": "공유하는 판단 축에서 두 선택이 반대쪽을 택한다. 한쪽을 고른 사람은 다른 쪽을 고를 가능성이 낮다.",
            "MIXED": "두 선택이 여러 판단 축을 공유하는데, 어떤 축에서는 같은 쪽이고 다른 축에서는 반대쪽이다.",
            "UNCLEAR": "두 선택이 공유하는 판단 축이 없거나, 같은 쪽인지 반대쪽인지 판단할 수 없다.",
        },
    },
}


def node_state(node, other_options=None):
    s = {"question": node["question"], "focal_option": node["option_text"]}
    if other_options is not None:
        s["other_options"] = other_options
    return s


def build_payload(left, right, prompt="v1", left_others=None, right_others=None):
    return {
        "model": MODEL,
        "state": {
            "task": TASK,
            "left": node_state(left, left_others),
            "right": node_state(right, right_others),
        },
        "questions": {
            "relevance": {"type": "score", **RELEVANCE[prompt]},
            "direction": {"type": "choice", **DIRECTION[prompt]},
        },
    }


def edge_weights(resp):
    """발표자료 정의: p_relevant = P(3)+P(4); support/opposite/mixed = p_relevant × P(방향)."""
    rel = resp["answers"]["relevance"]["probabilities"]
    d = resp["answers"]["direction"]["probabilities"]
    p_rel = rel.get("3", 0.0) + rel.get("4", 0.0)
    return {
        "p_relevant": p_rel,
        "support": p_rel * d.get("SAME", 0.0),
        "opposite": p_rel * d.get("OPPOSITE", 0.0),
        "mixed": p_rel * d.get("MIXED", 0.0),
    }


def _stub(payload):
    """키가 없을 때 쓰는 가짜 응답. 형식만 같고 값은 payload 해시로 만든 의미 없는 값."""
    rng = random.Random(hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).digest())

    def dist(keys):
        w = [rng.random() for _ in keys]
        t = sum(w)
        return {k: x / t for k, x in zip(keys, w)}

    rp = dist([str(i) for i in range(len(payload["questions"]["relevance"]["criteria"]))])
    dp = dist(list(payload["questions"]["direction"]["criteria"]))
    return {
        "model": "STUB",
        "answers": {
            "relevance": {"type": "score", "score": sum(int(k) * v for k, v in rp.items()),
                          "confidence": None, "legend": {}, "probabilities": rp},
            "direction": {"type": "choice", "choice": max(dp, key=dp.get), "confidence": None, "probabilities": dp},
        },
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }


class Jev:
    def __init__(self, max_retries=6, timeout=30.0):
        self.key = os.environ.get("TYPESAFE_API_KEY") or None
        self.stub = self.key is None
        self.max_retries = max_retries
        self.http = None if self.stub else httpx.Client(
            timeout=timeout, headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})

    def call(self, payload):
        if self.stub:
            return _stub(payload)
        for attempt in range(self.max_retries + 1):
            try:
                r = self.http.post(URL, content=json.dumps(payload, ensure_ascii=False).encode("utf-8"))
            except httpx.TransportError as e:
                if attempt == self.max_retries:
                    raise
                self._sleep(attempt, None, f"network {type(e).__name__}")
                continue
            if r.status_code == 200:
                return r.json()
            if r.status_code in RETRY_STATUS and attempt < self.max_retries:
                self._sleep(attempt, r.headers.get("retry-after"), f"HTTP {r.status_code}")
                continue
            raise RuntimeError(f"Jev HTTP {r.status_code}: {r.text[:500]}")

    @staticmethod
    def _sleep(attempt, retry_after, why):
        try:
            wait = float(retry_after)
        except (TypeError, ValueError):
            wait = min(60.0, 1.0 * 2 ** attempt) * (1 + random.random() * 0.25)
        print(f"  retry in {wait:.1f}s ({why})", flush=True)
        time.sleep(wait)
