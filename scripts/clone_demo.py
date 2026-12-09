"""클론 데모: 한 사람이 고른 선택지(노드)만으로, 공통 그래프를 따라 다른 질문의 답을 예측한다.

점수: 대상 질문의 선택지 o마다  Σ_c [support(c,o) − opposite_a1(c,o)]  (c = 그 사람이 다른 질문에서 고른 노드)
  - 엣지는 option_edges.csv의 쌍(left < right, 방향 없음)을 그대로 쓴다. 엣지가 없으면 0.
  - opposite_a1을 쓰는 이유: 처음엔 예비 라벨(agreement_report.md, 낮아짐 AUC 0.74 대 0.65)로 골랐다. 데모 성능으로는
    opposite와 차이가 잡음 수준이라(check_opposite_choice.py) 잠정적으로 그대로 둔다.
  - 고른 노드만 쓴다(미선택 ≠ 비선호). 같은 질문끼리는 엣지가 없으므로 대상 질문의 답은 자동으로 빠진다.
  - 네 선택지 모두 엣지가 없거나 1·2위 점수가 같으면 "근거 부족"으로 답하지 않는다.
공식은 고정이다. 페르소나·흔들린답으로 조정하지 않는다(흔들린답은 평가 결과를 나눠 보는 데만 쓴다).

사용:
  python clone_demo.py --persona 김도윤 --question q123     # 예측 + 근거
  python clone_demo.py --persona answers.csv --question q123  # 실제 사용자 답 (열: question_id, choice  예: q001,B)
  python clone_demo.py --eval                                # 두 페르소나 leave-one-out 평가
출력(--eval): data/processed/demo/loo_results.csv, loo_summary.json, loo_summary.md
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUT = ROOT / "data/processed/demo"
PERSONAS = ["김도윤", "박서연"]
N_EVIDENCE = 4


def load_graph():
    nodes = pd.read_csv(ROOT / "data/interim/option_nodes.csv", encoding="utf-8-sig", keep_default_na=False)
    edges = pd.read_csv(ROOT / "data/processed/option_edges.csv", encoding="utf-8-sig",
                        usecols=["left", "right", "support", "opposite_a1"])
    idx = {n: i for i, n in enumerate(nodes.node_id)}
    n = len(nodes)
    li, ri = edges.left.map(idx).to_numpy(), edges.right.map(idx).to_numpy()
    w = edges.support.to_numpy() - edges.opposite_a1.to_numpy()
    W, S, A = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n))
    has = np.zeros((n, n), bool)
    for M, v in ((W, w), (S, edges.support.to_numpy()), (A, edges.opposite_a1.to_numpy())):
        M[li, ri] = v
        M[ri, li] = v
    has[li, ri] = has[ri, li] = True
    return nodes, idx, W, S, A, has


def load_answers(spec, nodes):
    """페르소나 이름 또는 CSV(question_id, choice) → {qid: node_id}."""
    if spec in PERSONAS:
        df = pd.read_csv(RAW / "Aing_페르소나_답변.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
        return {q: f"{q}_{c.strip()}" for q, c in zip(df.qid, df[f"{spec}_선택"]) if c.strip()}
    df = pd.read_csv(spec, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    valid = set(nodes.node_id)
    ans = {}
    for q, c in zip(df.question_id.str.strip(), df.choice.str.strip()):
        nid = c if c.startswith("q") else f"{q}_{c.upper()}"
        if nid not in valid:
            sys.exit(f"알 수 없는 답: {q},{c}")
        ans[q] = nid
    return ans


def predict(qid, answers, nodes, idx, W, has):
    """대상 질문의 네 선택지 점수, 예측(없으면 None), 선택지별 엣지 수."""
    chosen = np.array([idx[n] for q, n in answers.items() if q != qid])
    opts = nodes.index[nodes.qid == qid].to_numpy()
    scores = W[np.ix_(opts, chosen)].sum(axis=1)
    n_edges = has[np.ix_(opts, chosen)].sum(axis=1)
    order = np.argsort(-scores)
    abstain = n_edges.sum() == 0 or np.isclose(scores[order[0]], scores[order[1]])
    pick = None if abstain else nodes.node_id[opts[order[0]]]
    return opts, scores, n_edges, pick, chosen


def evidence(opt, chosen, nodes, W, S, A, has, k=N_EVIDENCE):
    c = chosen[has[opt, chosen]]
    c = c[np.argsort(-np.abs(W[opt, c]))][:k]
    return [(nodes.node_id[j], nodes.question[j], nodes.option_text[j], S[opt, j], A[opt, j], W[opt, j]) for j in c]


def show(spec, qid, g):
    nodes, idx, W, S, A, has = g
    answers = load_answers(spec, nodes)
    if qid not in set(nodes.qid):
        sys.exit(f"없는 질문: {qid}")
    opts, scores, n_edges, pick, chosen = predict(qid, answers, nodes, idx, W, has)
    print(f"[{qid}] {nodes.question[opts[0]]}")
    print(f"근거로 쓴 답: {len(chosen)}개 (이 질문의 답은 제외)\n")
    for o, s, ne in sorted(zip(opts, scores, n_edges), key=lambda t: -t[1]):
        mark = "  ← 예측" if nodes.node_id[o] == pick else ""
        print(f"  {nodes.node_id[o]}  점수 {s:+.2f}  (연결 {ne}개)  {nodes.option_text[o]}{mark}")
    actual = answers.get(qid)
    print(f"\n예측: {pick or '근거 부족 (답하지 않음)'}   실제 답: {actual or '없음'}"
          + ("" if not (pick and actual) else ("  → 맞음" if pick == actual else "  → 틀림")))
    order = np.argsort(-scores)
    for rank, o in zip(["1위", "2위"], opts[order[:2]]):
        print(f"\n근거 — {rank} {nodes.node_id[o]} {nodes.option_text[o]}")
        for nid, q, t, s, a, w in evidence(o, chosen, nodes, W, S, A, has):
            print(f"  {w:+.2f} (support {s:.2f} − opposite_a1 {a:.2f})  {nid}: {q[:40]}… → {t}")


def binom_p_greater(k, n, p=0.25):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    ph = k / n
    c = (ph + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (c - h, c + h)


def evaluate(g):
    nodes, idx, W, S, A, has = g
    shaken = pd.read_csv(RAW / "Aing_답변_채점용_흔들린답.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    shaken_q = {(p, q) for p, q in zip(shaken["페르소나"], shaken.qid)}
    support_only = (g[0], g[1], S, S, A, has)  # 기준선: support만 (보고용)
    rows = []
    for p in PERSONAS:
        ans = load_answers(p, nodes)
        for q, actual in ans.items():
            for method, G in (("support−opposite_a1", g), ("support만 (기준선)", support_only)):
                _, scores, n_edges, pick, _ = predict(q, ans, G[0], G[1], G[2], G[5])
                rows.append({"persona": p, "method": method, "qid": q, "actual": actual, "pick": pick or "",
                             "abstain": pick is None, "correct": pick == actual, "n_edges": int(n_edges.sum()),
                             "margin": float(np.sort(scores)[-1] - np.sort(scores)[-2]), "shaken": (p, q) in shaken_q})
    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "loo_results.csv", index=False, encoding="utf-8-sig")

    def stats(d):
        n, k = len(d), int(d.correct.sum())
        a = d[~d.abstain]
        lo, hi = wilson(k, n)
        return {"n": n, "correct": k, "accuracy_all": k / n, "ci95_all": [lo, hi], "p_vs_25pct": binom_p_greater(k, n),
                "coverage": len(a) / n, "accuracy_answered": (a.correct.mean() if len(a) else float("nan")),
                "abstain": int(d.abstain.sum())}

    summary = {}
    for (p, m), d in res.groupby(["persona", "method"], sort=False):
        summary.setdefault(p, {})[m] = {"all": stats(d), "shaken": stats(d[d.shaken]), "not_shaken": stats(d[~d.shaken])}
    (OUT / "loo_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    md = ["# 클론 데모 leave-one-out 평가", "",
          "질문 하나를 가리고, 나머지 299개 답만으로 그 질문의 답을 예측한다. 무작위로 찍으면 25%.",
          "정확도(전체)는 '근거 부족'을 틀린 것으로 센다. p는 25%보다 높을 단측 이항검정, CI는 Wilson 95%.",
          "흔들린 문항은 일부러 성향과 다르게 고른 답이라 낮게 나오는 게 정상이다(보고용, 조정에 쓰지 않음).", "",
          "| 페르소나 | 방법 | 구분 | n | 정확도(전체) | 95% CI | p(>25%) | 응답률 | 정확도(응답한 것) |", "|---|---|---|---|---|---|---|---|---|"]
    for p, ms in summary.items():
        for m, parts in ms.items():
            for part, name in (("all", "전체"), ("not_shaken", "흔들리지 않은 문항"), ("shaken", "흔들린 문항")):
                s = parts[part]
                md.append(f"| {p} | {m} | {name} | {s['n']} | {s['accuracy_all']:.3f} | {s['ci95_all'][0]:.2f}–{s['ci95_all'][1]:.2f} | "
                          f"{s['p_vs_25pct']:.1e} | {s['coverage']:.2f} | {s['accuracy_answered']:.3f} |")
    (OUT / "loo_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--persona", help="김도윤 / 박서연 또는 답 CSV 경로 (question_id, choice)")
    ap.add_argument("--question", help="예측할 질문 id, 예: q123")
    ap.add_argument("--eval", action="store_true", help="두 페르소나 leave-one-out 평가")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    g = load_graph()
    if args.eval:
        evaluate(g)
    elif args.persona and args.question:
        show(args.persona, args.question, g)
    else:
        ap.error("--eval 또는 --persona 와 --question 을 주세요")


if __name__ == "__main__":
    main()
