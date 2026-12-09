"""profile.json → LLM(Gemini 또는 로컬)이 주장(claims) 목록을 쓰고 → 인용을 검사한 뒤 PROFILE.md로 렌더링한다.

LLM은 profile.json에 든 질문·선택만 보고 쓴다. 출력은 구조화 JSON:
  claims[] = {kind: summary|principle|condition|unconfirmed, text, evidence_ids[], counter_ids[]}
검사 (실패하면 오류를 알려 주고 최대 2번 다시 쓰게 함):
  - 모든 주장에 근거 질문 번호가 1개 이상 있다
  - 인용한 번호(근거·반례)가 모두 profile.json 안에 있다
  - 성격 유형·심리 상태 단어를 쓰지 않는다 (팀 규칙: 기록에 없는 것을 추론하지 않음)
  - 본문에 질문 번호를 직접 쓰지 않는다 (번호는 렌더링할 때 붙임)

사용: python write_profile_md.py --name 김도윤   → data/processed/profile/김도윤/PROFILE.md, profile_claims.json
"""
import argparse
import json
import re
import sys
from pathlib import Path

from build_profile import OUT, allowed_ids
from llm_client import get_llm

KINDS = {"summary": "요약", "principle": "판단 원칙", "condition": "조건", "unconfirmed": "미확인"}
BANNED = ["MBTI", "성격 유형", "내향", "외향", "불안", "트라우마", "우울", "애착", "강박", "자존감"]
SCHEMA = {"type": "object", "properties": {"claims": {"type": "array", "items": {
    "type": "object", "properties": {
        "kind": {"type": "string", "enum": list(KINDS)},
        "text": {"type": "string"},
        "evidence_ids": {"type": "array", "items": {"type": "string"}},
        "counter_ids": {"type": "array", "items": {"type": "string"}}},
    "required": ["kind", "text", "evidence_ids", "counter_ids"]}}}, "required": ["claims"]}

SYSTEM = """너는 한 사람의 질문 응답 기록을 정리하는 작성자다. 판단은 이미 그래프가 했고, 너는 그 결과를 문장으로 옮긴다.
규칙:
- 아래 기록에 있는 질문과 그 사람이 고른 선택만 근거로 쓴다. 기록에 없는 사실, 성격 유형, 심리 상태, 과거 경험, 동기를 추측하지 않는다.
- 각 주장은 한두 문장의 한국어로 쓰고, "~하는 편이다", "~를 우선한다"처럼 관찰된 선택 경향으로 표현한다.
- evidence_ids에는 그 주장을 직접 뒷받침하는 질문 번호(qNNN)를 2~6개 넣는다. 기록에 있는 번호만 쓴다.
- counter_ids에는 그 주장과 어긋나는 선택의 질문 번호를 넣는다(없으면 빈 배열). 긴장 목록이 주된 출처다.
- 본문(text)에는 질문 번호를 쓰지 않는다.
- 구성: summary 2~3개, principle 성향 군집마다 1개(최대 10개), condition 긴장 목록에서 3~6개("평소에는 A지만 B 상황에서는 C" 꼴), unconfirmed 1~3개(기록이 적거나 연결이 없는 영역).
- 전체 분량은 한국어 1,500~2,500자 안팎."""


def render_input(profile, compact=False):
    """compact: 요청 크기 상한이 작은 백엔드(Groq 무료)용. 군집 근거 4개, 질문 앞 30자, 긴장 8쌍, 미확인 카테고리당 2개."""
    qlen, n_ev, n_tens, n_unc = (30, 4, 8, 2) if compact else (70, None, None, None)

    def line(e):
        return (f"  - {e['qid']} {e['question'][:qlen]}… → {e['chosen']}" if compact
                else f"  - {e['qid']} [{e['category']}] {e['question'][:qlen]} → 고른 선택: {e['chosen']}")
    out = [f"응답 수: {profile['n_answers']}", "", "## 성향 군집 (함께 고르는 경향이 강한 선택 묶음)"]
    for t in profile["tendencies"]:
        out.append(f"{t['id']} (선택 {t['size']}개, 주요 카테고리: {', '.join(t['categories'])})")
        out += [line(e) for e in t["evidence"][:n_ev]]
    out += ["", "## 긴장 (반대 방향으로 판단되는 선택 쌍 → 조건·예외 후보)"]
    for c in profile["tensions"][:n_tens]:
        out.append(f"{c['id']}: {c['a']['qid']} '{c['a']['chosen']}' ↔ {c['b']['qid']} '{c['b']['chosen']}'")
        if not compact:
            out.append(f"    ({c['a']['question'][:50]} / {c['b']['question'][:50]})")
    out += ["", "## 연결이 없는 선택 (미확인 영역 후보)"]
    for u in profile["unconfirmed"]:
        out.append(f"{u['category']}: {u['count']}개 / 이 카테고리 응답 {u['total_in_category']}개")
        out += [line(e) for e in u["items"][:n_unc]]
    return "\n".join(out)


def check(claims, ok_ids):
    errs = []
    if not any(c["kind"] == "summary" for c in claims) or not any(c["kind"] == "principle" for c in claims):
        errs.append("summary와 principle이 각각 1개 이상 있어야 한다")
    for i, c in enumerate(claims):
        # json_object 모드(Groq)는 스키마를 강제하지 않으므로 빠진 칸을 채우거나 오류로 돌려보낸다
        c.setdefault("counter_ids", [])
        c.setdefault("evidence_ids", [])
        if c.get("kind") not in KINDS or not c.get("text"):
            errs.append(f"주장 {i + 1}: kind({'/'.join(KINDS)})와 text가 있어야 한다")
            continue
        if not c["evidence_ids"]:
            errs.append(f"주장 {i + 1}: 근거 번호가 없다")
        bad = [x for x in c["evidence_ids"] + c["counter_ids"] if x not in ok_ids]
        if bad:
            errs.append(f"주장 {i + 1}: 기록에 없는 번호 {bad}")
        if re.search(r"q\d{3}", c["text"]):
            errs.append(f"주장 {i + 1}: 본문에 질문 번호를 썼다")
        hit = [w for w in BANNED if w in c["text"]]
        if hit:
            errs.append(f"주장 {i + 1}: 금지 표현 {hit}")
    return errs


def write_profile(profile, gem, max_retries=2):
    """(claims, markdown, 시도 횟수) 반환. 검사를 끝내 통과하지 못하면 RuntimeError."""
    ok_ids = allowed_ids(profile)
    prompt = "다음 기록으로 프로필 주장 목록을 작성하라.\n\n" + render_input(profile, getattr(gem, "compact", False))
    for attempt in range(max_retries + 1):
        out, _ = gem.json(prompt, SCHEMA, system=SYSTEM)
        claims = out["claims"]
        errs = check(claims, ok_ids)
        if not errs:
            return claims, render_md(claims, profile), attempt + 1
        prompt += "\n\n## 이전 답의 문제 (모두 고쳐서 다시 작성하라)\n" + "\n".join(f"- {e}" for e in errs)
    raise RuntimeError("인용 검사 실패: " + "; ".join(errs))


def render_md(claims, profile):
    md = ["# PROFILE", "", f"응답 {profile['n_answers']}개를 공통 그래프에 투영한 결과를 바탕으로 작성. "
          "괄호 안 번호는 근거 질문(반례는 어긋나는 선택). 기록에 없는 내용은 추측하지 않았다.", ""]
    for kind, title in KINDS.items():
        cs = [c for c in claims if c["kind"] == kind]
        if not cs:
            continue
        md += [f"## {title}", ""]
        for c in cs:
            cite = "근거: " + ", ".join(c["evidence_ids"]) + (" · 반례: " + ", ".join(c["counter_ids"]) if c["counter_ids"] else "")
            md.append(f"- {c['text']} ({cite})")
        md.append("")
    return "\n".join(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="data/processed/profile/<name>/profile.json")
    ap.add_argument("--llm", help="gemini | local (기본: .env의 LLM_BACKEND)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    d = OUT / args.name
    profile = json.loads((d / "profile.json").read_text(encoding="utf-8"))
    gem = get_llm(args.llm)
    claims, md, attempts = write_profile(profile, gem)
    (d / "profile_claims.json").write_text(json.dumps(claims, ensure_ascii=False, indent=1), encoding="utf-8")
    (d / "PROFILE.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"\n시도 {attempts}회, LLM {gem.model} 호출 {gem.usage['calls']}회(캐시 {gem.usage['cached']}), "
          f"토큰 입력 {gem.usage['input']:,} 출력 {gem.usage['output']:,}")


if __name__ == "__main__":
    main()
