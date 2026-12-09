"""피드백으로 클론을 사용자에게 맞춰 간다: 기록 → 답 집합 반영 → 프로필 주장 갱신(바뀐 것만).

1) 기록: data/processed/feedback/<user>/feedback.jsonl
   {id: f001…, question_id, predicted, verdict: correct|wrong, actual_choice, reason, timestamp}
   actual_choice는 그 사람의 답 집합에 고른 노드로 들어간다(source=feedback). 같은 질문에 기존 답이 있으면
   피드백이 이기고, 기존 답은 기록(history)에 남는다. 이후 예측(--predict)은 바로 이 답 집합을 쓴다.
2) 프로필 갱신 (규칙은 고정, 페르소나·흔들린답으로 조정하지 않음):
   - profile.json은 새 답 집합으로 다시 투영한다(그래프만, 무료). 주장 목록을 처음부터 다시 쓰지는 않는다.
   - 주장마다 근거 질문의 현재 답 노드와 피드백 노드 f 사이 엣지를 본다(build_profile과 같은 기준값):
       반대: max opposite_a1(f, 근거) ≥ 전체 엣지 opposite_a1의 95 백분위 → 반례(counter_ids)에 피드백 번호 추가
       동의: (반대가 아니고) max support(f, 근거) ≥ 0.5                → 근거(evidence_ids)에 피드백 번호 추가
     둘 다 걸리면 반례로 센다(보수적).
   - 피드백 질문이 주장의 근거였는데 답이 바뀌었으면, 그 질문 번호를 근거에서 빼고 반례로 옮긴다.
   - 판단 원칙(principle)은 반례 수 ≥ 근거 수 / 2 가 되면 조건(condition)으로 내리고 '반례 누적' 표시.
   - 바뀐 주장만 LLM이 문장을 고친다(갱신 1번에 호출 1번, --no-llm이면 문장 그대로). 번호는 문장에 쓰지 않고
     렌더링할 때 붙인다. PROFILE.md 끝에 변경 기록을 남긴다.
   시작 주장은 data/processed/profile/<user>/profile_claims.json. 갱신본은 피드백 폴더에 따로 저장한다(원본은 그대로).

사용:
  python feedback.py --user 김도윤 --question q123 --feedback wrong --actual q123_D --reason "계획을 다시 짜는 편" [--llm groq | --no-llm]
  python feedback.py --user 김도윤 --predict q124      # 피드백을 반영한 답 집합으로 예측
"""
import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path

import numpy as np

from build_profile import OPP_PCT, SUPPORT_T, build_profile, load
from clone_demo import load_answers, load_graph, predict
from llm_client import get_llm
from write_profile_md import BANNED, KINDS, render_md

ROOT = Path(__file__).resolve().parents[1]
FB = ROOT / "data/processed/feedback"
PROF = ROOT / "data/processed/profile"

REWRITE_SCHEMA = {"type": "object", "properties": {"claims": {"type": "array", "items": {
    "type": "object", "properties": {"i": {"type": "integer"}, "text": {"type": "string"}},
    "required": ["i", "text"]}}}, "required": ["claims"]}
REWRITE_SYSTEM = """너는 한 사람의 프로필 주장을 고치는 작성자다. 사용자가 클론의 예측에 피드백을 줬고, 그래프가 이미
어느 주장과 맞는지(동의) 어긋나는지(반례)를 판정했다. 너는 그 판정에 맞게 주장 문장만 고친다.
규칙: 한두 문장 한국어, 관찰된 선택 경향으로만 쓴다. 기록에 없는 성격·심리·동기를 추측하지 않는다.
반례가 붙은 주장은 언제 그렇지 않은지(조건)를 드러내게 고치고, 동의가 붙은 주장은 뜻을 바꾸지 않는다.
문장에 질문 번호(qNNN)나 피드백 번호(fNNN)를 쓰지 않는다. 출력: {"claims": [{"i": 번호, "text": 고친 문장}]}"""


def user_name(spec):
    return spec if not spec.endswith(".csv") else Path(spec).stem


def read_feedback(name):
    p = FB / name / "feedback.jsonl"
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def answers_with_feedback(spec, nodes):
    """기존 답 + 피드백(나중 것이 이김). (answers, history[{qid, old, new, feedback_id}])."""
    ans = load_answers(spec, nodes)
    history = []
    for f in read_feedback(user_name(spec)):
        q, new = f["question_id"], f["actual_choice"]
        if ans.get(q) != new:
            history.append({"qid": q, "old": ans.get(q), "new": new, "feedback_id": f["id"]})
        ans[q] = new
    return ans, history


def judge(claims, fnode, fq, ans, idx, S, A, opp_t):
    """피드백 노드가 각 주장에 동의/반대하는지. [(i, 'agree'|'conflict'|'moved', 값)]."""
    out = []
    for i, c in enumerate(claims):
        ev = [ans[q] for q in c["evidence_ids"] if q in ans and q != fq]
        if fq in c["evidence_ids"]:
            out.append((i, "moved", None))
        if not ev:
            continue
        f, e = idx[fnode], [idx[n] for n in ev]
        a, s = A[f, e].max(), S[f, e].max()
        if a >= opp_t:
            out.append((i, "conflict", float(a)))
        elif s >= SUPPORT_T:
            out.append((i, "agree", float(s)))
    return out


def rewrite(claims, changed, fb, node_text, llm, max_retries=2):
    """바뀐 주장만 LLM이 고친다. 검사(번호 없음, 금지어 없음, 빠짐 없음)를 통과하지 못하면 원문 유지."""
    items = "\n".join(f"{i}. [{KINDS[claims[i]['kind']]}] {claims[i]['text']}  ← 이번 피드백: {how}"
                      for i, how in changed.items())
    prompt = (f"피드백: 질문 '{node_text['question']}'에 사용자가 '{node_text['chosen']}'를 골랐다고 알려 줬다"
              f"(클론 예측은 {fb['verdict'] == 'correct' and '맞음' or '틀림'}). 이유: {fb.get('reason') or '없음'}\n\n"
              f"고칠 주장:\n{items}")
    for _ in range(max_retries + 1):
        out, _ = llm.json(prompt, REWRITE_SCHEMA, system=REWRITE_SYSTEM)
        got = {c.get("i"): c.get("text", "") for c in out.get("claims", []) if isinstance(c, dict)}
        errs = [f"{i}번이 빠졌다" for i in changed if not got.get(i)]
        errs += [f"{i}번: 번호를 문장에 썼다" for i, t in got.items() if re.search(r"[qf]\d{3}", t or "")]
        errs += [f"{i}번: 금지 표현" for i, t in got.items() if any(w in (t or "") for w in BANNED)]
        if not errs:
            return {i: got[i] for i in changed}
        prompt += "\n\n## 이전 답의 문제\n" + "\n".join(f"- {e}" for e in errs)
    print("LLM 문장 검사 실패 → 문장은 그대로 두고 근거만 갱신:", errs)
    return {}


def update_profile(spec, fb, llm=None):
    """피드백 1건을 반영해 프로필을 갱신한다. 바뀐 주장 목록을 돌려준다."""
    name = user_name(spec)
    d = FB / name
    nodes, edges = load()
    g = load_graph()
    _, idx, _, S, A, _ = g
    opp_t = float(np.percentile(edges.opposite_a1, OPP_PCT))
    ans, history = answers_with_feedback(spec, nodes)
    (d / "profile.json").write_text(json.dumps(build_profile(ans, nodes, edges), ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    cp = d / "profile_claims.json"
    claims = json.loads((cp if cp.exists() else PROF / name / "profile_claims.json").read_text(encoding="utf-8"))

    fq, fnode, fid = fb["question_id"], fb["actual_choice"], fb["id"]
    answer_changed = any(h["feedback_id"] == fid for h in history)
    changed, log = {}, []
    for i, how, v in judge(claims, fnode, fq, ans, idx, S, A, opp_t):
        c = claims[i]
        if how == "moved":
            if not answer_changed:
                continue  # 같은 답을 다시 확인한 것: 근거 그대로
            c["evidence_ids"].remove(fq)
            c["counter_ids"].append(fq)
            changed[i] = "이 주장의 근거였던 질문의 답이 바뀌어 반례로 옮김"
        elif how == "conflict":
            c["counter_ids"].append(fid)
            changed[i] = f"반례 (반대 관계 {v:.2f})"
        else:
            c["evidence_ids"].append(fid)
            changed[i] = changed.get(i, f"동의 (함께 고름 {v:.2f})")
        if c["kind"] == "principle" and len(c["counter_ids"]) >= len(c["evidence_ids"]) / 2:
            c["kind"], c["note"] = "condition", "반례 누적"
            changed[i] += " → 판단 원칙에서 조건으로 내림"
    old_text = {i: claims[i]["text"] for i in changed}
    if llm is not None and changed:
        info = nodes.set_index("node_id")
        new = rewrite(claims, changed, fb, {"question": info.question[fnode], "chosen": info.option_text[fnode]}, llm)
        for i, t in new.items():
            claims[i]["text"] = t
    for i, how in changed.items():
        log.append({"feedback_id": fid, "claim": i, "change": how, "before": old_text[i], "after": claims[i]["text"]})

    cp.write_text(json.dumps(claims, ensure_ascii=False, indent=1), encoding="utf-8")
    with (d / "changelog.jsonl").open("a", encoding="utf-8") as fh:
        for r in log or [{"feedback_id": fid, "claim": None, "change": "바뀐 주장 없음"}]:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    render(d, claims, ans)
    return log


def render(d, claims, ans):
    shown = [dict(c, text=c["text"] + (" [반례 누적]" if c.get("note") else "")) for c in claims]
    md = render_md(shown, {"n_answers": len(ans)}).splitlines()
    md += ["", "## 변경 기록", "", "피드백 번호(fNNN)는 feedback.jsonl의 기록이다.", ""]
    for l in (d / "changelog.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(l)
        if r["claim"] is None:
            md.append(f"- {r['feedback_id']}: {r['change']}")
        else:
            md.append(f"- {r['feedback_id']} → 주장 {r['claim'] + 1}: {r['change']}" +
                      (f"\n  - 전: {r['before']}\n  - 후: {r['after']}" if r["before"] != r["after"] else ""))
    (d / "PROFILE.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", required=True, help="김도윤 / 박서연 또는 답 CSV")
    ap.add_argument("--question")
    ap.add_argument("--feedback", choices=["correct", "wrong"])
    ap.add_argument("--actual", help="실제 고른 선택지, 예: q123_D (wrong이면 필수)")
    ap.add_argument("--reason", default="")
    ap.add_argument("--llm", help="groq | gemini | local (바뀐 주장 문장 고치기)")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--predict", help="피드백 반영 답 집합으로 이 질문을 예측")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    g = load_graph()
    nodes = g[0]
    ans, _ = answers_with_feedback(args.user, nodes)

    if args.predict:
        opts, scores, _, pick, _ = predict(args.predict, ans, *g[:3], g[5])
        for o, s in sorted(zip(nodes.node_id[opts], scores), key=lambda x: -x[1]):
            print(f"  {o} {s:+.2f} {nodes.set_index('node_id').option_text[o]}")
        print("예측:", pick or "근거 부족")
        return
    if not (args.question and args.feedback):
        ap.error("--predict 또는 --question 과 --feedback 을 주세요")
    _, _, _, pick, _ = predict(args.question, ans, *g[:3], g[5])
    actual = args.actual or pick
    if args.feedback == "wrong" and (not args.actual or args.actual == pick):
        ap.error("wrong이면 --actual에 예측과 다른 실제 선택지를 주세요")
    if actual not in set(nodes.node_id) or not actual.startswith(args.question + "_"):
        ap.error(f"알 수 없는 선택지: {actual}")
    name = user_name(args.user)
    (FB / name).mkdir(parents=True, exist_ok=True)
    fb = {"id": f"f{len(read_feedback(name)) + 1:03d}", "question_id": args.question, "predicted": pick,
          "verdict": args.feedback, "actual_choice": actual, "reason": args.reason,
          "timestamp": dt.datetime.now().isoformat(timespec="seconds")}
    with (FB / name / "feedback.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(fb, ensure_ascii=False) + "\n")
    print(f"기록 {fb['id']}: {args.question} 예측 {pick} → {args.feedback}, 실제 {actual}")
    llm = None if args.no_llm else get_llm(args.llm)
    log = update_profile(args.user, fb, llm)
    if not log:
        print("바뀐 주장 없음 (피드백 노드와 강하게 연결된 주장이 없다)")
    for r in log:
        print(f"\n주장 {r['claim'] + 1}: {r['change']}\n  전: {r['before']}\n  후: {r['after']}")
    if llm is not None:
        print(f"\nLLM {llm.model}: 호출 {llm.usage['calls']}회(캐시 {llm.usage['cached']}), "
              f"토큰 입력 {llm.usage['input']:,} 출력 {llm.usage['output']:,}")
    print(f"→ {FB / name / 'PROFILE.md'}")


if __name__ == "__main__":
    main()
