"""웹 데모의 자유 질문 검색용: 300문항을 Gemini 임베딩으로 미리 계산해 web/data/q_emb.json에 둔다.

bge-m3(1024차원, 2GB)는 브라우저에서 돌리기 어렵다. 웹에서는 사용자의 Gemini 키로 새 질문만 같은 모델로
임베딩해 이 파일과 비교한다(같은 모델·같은 차원이어야 공간이 맞는다). Groq 키만 있으면 웹은 글자 2-gram
유사도로 대신 찾는다. 그래프 점수에는 임베딩을 쓰지 않는다.

입력 문장: "질문: <질문> / 선택지: A … | B … | C … | D …" (문항 단위, task RETRIEVAL_DOCUMENT)
출력: {model, dim, task, vectors: base64(float32 [300×dim], L2 정규화)}
호출: batchEmbedContents 6회(50개씩, 무료 등급은 분당 100개라 호출 사이 61초 대기). 키는 .env의 GEMINI_API_KEY (출력·기록하지 않음).

사용: python export_web_embeddings.py [--model gemini-embedding-001] [--dim 768]
"""
import argparse
import base64
import json
import os
import re
import time
from pathlib import Path

import httpx
import numpy as np
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web/data"


def doc_text(q):
    return f"질문: {q['q']} / 선택지: " + " | ".join(f"{l} {t}" for l, t in zip("ABCD", q["opts"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-embedding-001")
    ap.add_argument("--dim", type=int, default=768)
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("GEMINI_API_KEY 가 .env 에 없습니다.")
    qs = json.loads((OUT / "questions.json").read_text(encoding="utf-8"))
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{args.model}:batchEmbedContents"
    vecs = []
    with httpx.Client(timeout=120, headers={"x-goog-api-key": key}) as http:
        for i in range(0, len(qs), 50):
            if i:
                time.sleep(61)
            reqs = [{"model": f"models/{args.model}", "content": {"parts": [{"text": doc_text(q)}]},
                     "taskType": "RETRIEVAL_DOCUMENT", "outputDimensionality": args.dim} for q in qs[i:i + 50]]
            for attempt in range(5):
                r = http.post(url, json={"requests": reqs})
                if r.status_code != 429 or "PerDay" in r.text:
                    break
                time.sleep(65)  # 분당 한도: 창이 지나면 다시
            if r.status_code != 200:
                ids = re.findall(r'"quotaId": "([^"]+)"', r.text)
                raise SystemExit(f"HTTP {r.status_code} {ids}: {r.text[:200]}")
            print(f"  {i + len(reqs)}/{len(qs)}", flush=True)
            vecs += [e["values"] for e in r.json()["embeddings"]]
    v = np.array(vecs, dtype=np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    (OUT / "q_emb.json").write_text(json.dumps({"model": args.model, "dim": v.shape[1], "task": "RETRIEVAL_DOCUMENT",
                                                "vectors": base64.b64encode(v.tobytes()).decode()}), encoding="utf-8")
    sim = v @ v.T
    np.fill_diagonal(sim, -1)
    print(f"{v.shape} → {OUT / 'q_emb.json'}; 가장 가까운 문항 코사인 평균 {sim.max(1).mean():.3f}")


if __name__ == "__main__":
    main()
