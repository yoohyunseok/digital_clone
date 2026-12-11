"""웹 데모 블라인드 평가 결과(내보낸 JSON 여러 개)를 합쳐 비교한다. API 호출 없음.

평가 설계 (web/js/app.js, 세트는 web/data/sets.json에 고정):
  1차: 학습 답만으로 평가 40문항(E1 20 + E2 20)을 그래프만 / 프로필+LLM으로 예측해 잠근다 → 사용자가 E1에 답한다.
  피드백: E1 답(과 이유)을 피드백으로 넣는다 (답 집합에 추가 + 프로필 주장 규칙 갱신 + LLM 문장 수정 1회).
  2차: E2 20문항을 다시 예측해 잠근다 → 사용자가 E2에 답한다.
비교 (짝지은 비교는 같은 사람·같은 문항끼리, McNemar 정확검정 = 어긋난 쌍의 양측 이항검정):
  그래프만 vs 프로필+LLM: 1차, E1+E2 (사람당 40문항)
  피드백 전 vs 후: E2 (사람당 20문항), 그래프와 프로필+LLM 각각
  top-1: 첫 예측이 맞음(그래프가 '근거 부족'이면 틀림). top-2: 두 예측 안에 답이 있음. 무작위 기준 0.25 / 0.50.

사용: python analyze_web_eval.py 파일1.json 파일2.json ...   (기본: data/web_eval/raw/*.json)
출력: data/web_eval/report.md (내보낸 원본은 개인 답이라 data/web_eval/raw/에 두고 커밋하지 않는다)
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/web_eval"


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def mcnemar_p(b, c):
    """어긋난 쌍 b(앞만 맞음), c(뒤만 맞음)의 양측 정확검정."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def rows_of(d):
    """한 사람의 평가 기록 → [(user, qid, part, condition, top1, top2)]."""
    E, user = d["eval"], d.get("name") or "익명"
    ans = {q: v["choice"] for part in ("e1", "e2") for q, v in E.get(part, {}).items()}
    out = []
    for rnd in ("r1", "r2"):
        if not E.get(rnd):
            continue
        for q, p in E[rnd]["preds"].items():
            if q not in ans:
                continue
            part = "E1" if q in E.get("e1", {}) else "E2"
            g = p["graph"]
            gpair = [g["pick"], g["top2"][1]] if g["pick"] else [None, None]
            lpair = [p["llm"].get("first"), p["llm"].get("second")]
            stage = "전" if rnd == "r1" else "후"
            for cond, pair in (("그래프만", gpair), ("프로필+LLM", lpair)):
                out.append({"user": user, "qid": q, "part": part, "stage": stage, "cond": cond,
                            "top1": pair[0] == ans[q], "top2": ans[q] in pair})
    return out


def acc_line(name, rs):
    n = len(rs)
    if not n:
        return f"| {name} | 0 | – | – |"
    k1, k2 = sum(r["top1"] for r in rs), sum(r["top2"] for r in rs)
    lo, hi = wilson(k1, n)
    return f"| {name} | {n} | {k1 / n:.2f} ({max(lo, 0):.2f}–{hi:.2f}) | {k2 / n:.2f} |"


def paired(a, b, metric):
    """a, b: 같은 (user, qid) 키의 행들. (n, a만 맞음, b만 맞음, p)."""
    ka = {(r["user"], r["qid"]): r[metric] for r in a}
    kb = {(r["user"], r["qid"]): r[metric] for r in b}
    keys = ka.keys() & kb.keys()
    only_a = sum(ka[k] and not kb[k] for k in keys)
    only_b = sum(kb[k] and not ka[k] for k in keys)
    return len(keys), only_a, only_b, mcnemar_p(only_a, only_b)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    files = [Path(f) for f in args.files] or sorted((OUT / "raw").glob("*.json"))
    if not files:
        sys.exit("평가 결과 JSON이 없습니다. 웹 데모에서 내보낸 파일을 data/web_eval/raw/에 두세요.")
    data, rows = [], []
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("kind") != "digital-clone-export" or not d.get("eval", {}).get("r1"):
            errs = d.get("errors") or []
            print(f"건너뜀 (평가 기록 없음): {f.name}" + (f" — 마지막 오류: {errs[-1]['t']} {errs[-1]['action']}: {errs[-1]['message'][:120]}" if errs else ""))
            continue
        data.append(d)
        rows += rows_of(d)
    users = sorted({r["user"] for r in rows})
    sel = lambda **kw: [r for r in rows if all(r[k] == v for k, v in kw.items())]

    md = ["# 웹 데모 블라인드 평가", "",
          f"참여자 {len(users)}명: " + ", ".join(
              f"{d.get('name') or '익명'}(학습 답 {d['eval']['r1']['n_answers']}개, LLM {d['eval']['r1'].get('model', '?')}, "
              f"평가 완료 {'예' if d['eval'].get('done') else '아니오'})" for d in data), "",
          "괄호는 top-1의 Wilson 95% CI. 무작위 기준 top-1 0.25, top-2 0.50.", ""]
    for scope, us in [("전체", users)] + ([(u, [u]) for u in users] if len(users) > 1 else []):
        R = [r for r in rows if r["user"] in us]
        s = lambda **kw: [r for r in R if all(r[k] == v for k, v in kw.items())]
        md += [f"## {scope}", "", "| 조건 | n | top-1 | top-2 |", "|---|---|---|---|",
               acc_line("그래프만, 1차 (E1+E2)", s(cond="그래프만", stage="전")),
               acc_line("프로필+LLM, 1차 (E1+E2)", s(cond="프로필+LLM", stage="전")),
               acc_line("그래프만, 피드백 전 (E2)", s(cond="그래프만", stage="전", part="E2")),
               acc_line("그래프만, 피드백 후 (E2)", s(cond="그래프만", stage="후", part="E2")),
               acc_line("프로필+LLM, 피드백 전 (E2)", s(cond="프로필+LLM", stage="전", part="E2")),
               acc_line("프로필+LLM, 피드백 후 (E2)", s(cond="프로필+LLM", stage="후", part="E2")), ""]
    md += ["## 짝지은 비교 (전체)", "", "| 비교 | 지표 | n | 앞만 맞음 | 뒤만 맞음 | McNemar p |", "|---|---|---|---|---|---|"]
    for name, a, b in [("그래프만 vs 프로필+LLM (1차)", sel(cond="그래프만", stage="전"), sel(cond="프로필+LLM", stage="전")),
                       ("그래프: 피드백 전 vs 후 (E2)", sel(cond="그래프만", stage="전", part="E2"), sel(cond="그래프만", stage="후", part="E2")),
                       ("LLM: 피드백 전 vs 후 (E2)", sel(cond="프로필+LLM", stage="전", part="E2"), sel(cond="프로필+LLM", stage="후", part="E2"))]:
        for m in ("top1", "top2"):
            n, oa, ob, p = paired(a, b, m)
            md.append(f"| {name} | {m} | {n} | {oa} | {ob} | {p:.2f} |")
    n_reason = sum(bool(v.get("reason")) for d in data for v in d["eval"].get("e1", {}).values())
    md += ["", "## 한계", "",
           f"- 참여자가 {len(users)}명이고 사람당 평가 문항이 40개(피드백 비교는 20개)다. 정확도 0.1 차이도 우연으로 설명될 수 있는 크기이며, "
           "위 p값은 문항을 독립으로 본 것이라 사람 간 차이를 반영하지 않는다. 결과는 사례 보고로 읽어야 한다.",
           "- 평가 세트는 미리 고정했고(seed 42, 카테고리 층화) 결과를 보고 바꾸지 않았다. 참여자 모두 같은 세트를 푼다.",
           "- '피드백 후'의 그래프 예측은 E1 답 20개가 학습 답에 더해진 효과다. 프로필+LLM은 여기에 주장 갱신(규칙)과 문장 수정이 더해진다.",
           f"- E1에서 이유를 적은 문항: {n_reason}개. LLM은 temperature 0이어도 결정적이지 않을 수 있다.",
           "- 참여자가 팀과 가까운 사람이면 문항에 익숙해 답이 더 일관될 수 있다."]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
