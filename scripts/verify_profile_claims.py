"""PROFILE 주장(profile_claims.json)을 Jev로 검증한다 — 레퍼런스의 noul 질문(supported / overgeneralized).

주장 하나당 Jev 1회: state = 주장 문장 + 인용한 질문과 그 사람이 고른 선택(근거·반례).
  supported       0–4: 인용한 선택이 주장을 뒷받침하는 정도.  통과 기준 P(≥3) ≥ 0.75
  overgeneralized 0–4: 주장이 인용한 선택보다 넓게 일반화한 정도. 통과 기준 P(≥3) ≤ 0.25
주의: Jev 관련성 판정은 사람 정답과 거의 맞지 않았다(AUC 0.55, data/labels/agreement_report.md).
      그래서 이 검증은 참고용이며, 통과했다고 주장이 맞다는 보장은 없다.

기본은 비용 추정만 한다 (호출 없음). 실제 호출은 --run --allow-jev 둘 다 있어야 한다(유료).
토큰 추정: 그래프 전체 실행 실측(35,684,176 토큰 / 33,547회)으로 '페이로드 글자 수 → 토큰' 비율을 구해 적용.
사용: python verify_profile_claims.py --name 김도윤 [--name 박서연]
"""
import argparse
import json
import sys

import pandas as pd

from build_profile import OUT, ROOT
from jev_client import MODEL, PRICE_PER_INPUT_TOKEN, Jev, build_payload

MEASURED_TOKENS, MEASURED_CALLS = 35_684_176, 33_547  # data/interim/jev_full_run.log
LEVELS = ["전혀 아니다", "조금 그렇다", "어느 정도 그렇다", "대체로 그렇다", "완전히 그렇다"]
QUESTIONS = {
    "supported": {"type": "score", "instructions": "cited_records의 선택들이 claim을 뒷받침하는가? counter_records는 어긋나는 선택이다.",
                  "criteria": [f"{i}: {t}" for i, t in enumerate(LEVELS)]},
    "overgeneralized": {"type": "score", "instructions": "claim이 cited_records의 선택들이 보여 주는 범위보다 넓게 일반화했는가?",
                        "criteria": [f"{i}: {t}" for i, t in enumerate(LEVELS)]},
}


def payload(claim, records):
    def rec(q):
        return {"question": records[q]["question"], "chosen": records[q]["chosen"]}
    return {"model": MODEL, "state": {"task": "프로필 주장 검증", "claim": claim["text"],
                                      "cited_records": [rec(q) for q in claim["evidence_ids"]],
                                      "counter_records": [rec(q) for q in claim["counter_ids"]]},
            "questions": QUESTIONS}


def tokens_per_char():
    nodes = pd.read_csv(ROOT / "data/interim/option_nodes.csv", encoding="utf-8-sig", keep_default_na=False)
    edges = pd.read_csv(ROOT / "data/processed/option_edges.csv", encoding="utf-8-sig", usecols=["left", "right"]).sample(300, random_state=0)
    info = nodes.set_index("node_id")
    others = nodes.groupby("qid").option_text.apply(list)
    chars = []
    for l, r in zip(edges.left, edges.right):
        lo = [t for t in others[info.qid[l]] if t != info.option_text[l]]
        ro = [t for t in others[info.qid[r]] if t != info.option_text[r]]
        p = build_payload(info.loc[l], info.loc[r], "v1", lo, ro)
        chars.append(len(json.dumps(p, ensure_ascii=False)))
    return (MEASURED_TOKENS / MEASURED_CALLS) / (sum(chars) / len(chars))


def records_for(name):
    prof = json.loads((OUT / name / "profile.json").read_text(encoding="utf-8"))
    nodes = pd.read_csv(ROOT / "data/interim/option_nodes.csv", encoding="utf-8-sig", keep_default_na=False)
    from clone_demo import load_answers
    ans = load_answers(name, nodes)
    info = nodes.set_index("node_id")
    return prof, {q: {"question": info.question[n], "chosen": info.option_text[n]} for q, n in ans.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", action="append", required=True)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--allow-jev", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    ratio = tokens_per_char()
    total_calls = total_tokens = 0
    for name in args.name:
        claims = json.loads((OUT / name / "profile_claims.json").read_text(encoding="utf-8"))
        _, records = records_for(name)
        ps = [payload(c, records) for c in claims]
        tok = sum(len(json.dumps(p, ensure_ascii=False)) for p in ps) * ratio
        total_calls += len(ps)
        total_tokens += tok
        print(f"{name}: 주장 {len(ps)}개 → Jev {len(ps)}회, 예상 입력 {tok:,.0f} 토큰, ${tok * PRICE_PER_INPUT_TOKEN:.5f}")
        if args.run:
            if not args.allow_jev:
                sys.exit("Jev는 유료 호출이다. --allow-jev 가 필요하다.")
            jev = Jev()
            out = []
            for c, p in zip(claims, ps):
                r = jev.call(p)
                pr = {k: r["answers"][k]["probabilities"] for k in QUESTIONS}
                sup = pr["supported"].get("3", 0) + pr["supported"].get("4", 0)
                over = pr["overgeneralized"].get("3", 0) + pr["overgeneralized"].get("4", 0)
                out.append({**c, "model": r["model"], "p_supported": sup, "p_overgeneralized": over,
                            "pass": sup >= 0.75 and over <= 0.25})
            (OUT / name / "claims_verified.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"  통과 {sum(o['pass'] for o in out)}/{len(out)}, model {out[0]['model']}")
    print(f"합계: Jev {total_calls}회, 입력 약 {total_tokens:,.0f} 토큰, 약 ${total_tokens * PRICE_PER_INPUT_TOKEN:.4f} "
          f"(비율 {ratio:.3f} 토큰/글자, 가격 $0.042/1M 입력)")


if __name__ == "__main__":
    main()
