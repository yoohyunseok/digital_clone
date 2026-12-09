"""피드백 시뮬레이션: 피드백이 쌓이면 클론 예측이 나아지는가 (그래프만, API 호출 없음).

페르소나마다 seed 0–4로 300문항을 섞어
  아는 답 100개 / 시험 100개(피드백에 절대 안 씀) / 피드백 풀 100개
로 나눈다. 예측은 clone_demo와 같은 공식(Σ support − opposite_a1, 고른 노드만).
  - 피드백(전부): 풀 문항을 순서대로 클론이 예측 → 페르소나의 실제 답을 피드백으로 받아 답 집합에 추가.
  - 대조군(그냥 추가): 같은 풀의 답을 다른 무작위 순서로 예측·피드백 없이 추가.
    그래프만 쓰면 피드백 = 답이 하나 더 생기는 것이라, 두 곡선은 순서 차이 말고는 같아야 한다.
  - 피드백(틀린 것만): 예측이 틀린 풀 문항만 답을 추가. 같은 개수를 무작위로 추가한 대조군과 비교.
10개 추가할 때마다 시험 100문항 top-1 / top-2를 잰다. '근거 부족'은 top-1에서 틀린 것으로 센다.
흔들린답 파일은 쓰지 않는다. 가상 페르소나 두 명이라 실제 사용자에게 그대로 옮길 수는 없다.

사용: python eval_feedback.py
출력: data/processed/feedback/eval_feedback.{csv,md}
"""
import sys

import numpy as np
import pandas as pd

from clone_demo import PERSONAS, ROOT, load_answers, load_graph

OUT = ROOT / "data/processed/feedback"
SEEDS = [0, 1, 2, 3, 4]
STEP = 10


def scores_for(q, ans, g):
    nodes, idx, W, _, _, has = g
    chosen = np.array([idx[n] for qq, n in ans.items() if qq != q])
    opts = nodes.index[nodes.qid == q].to_numpy()
    if len(chosen) == 0:
        return list(nodes.node_id[opts]), np.zeros(len(opts)), True
    s = W[np.ix_(opts, chosen)].sum(axis=1)
    no_edge = has[np.ix_(opts, chosen)].sum() == 0
    order = np.argsort(-s, kind="stable")
    abstain = no_edge or np.isclose(s[order[0]], s[order[1]])
    return list(nodes.node_id[opts[order]]), abstain, no_edge


def hit(q, ans, truth, g):
    ids, abstain, no_edge = scores_for(q, ans, g)
    return (not abstain) and ids[0] == truth[q], (not no_edge) and truth[q] in ids[:2]


def test_acc(ans, test, truth, g):
    h = [hit(q, ans, truth, g) for q in test]
    return np.mean([a for a, _ in h]), np.mean([b for _, b in h])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    g = load_graph()
    rows, online = [], []
    for p in PERSONAS:
        truth = load_answers(p, g[0])
        qids = sorted(truth)
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            perm = [qids[i] for i in rng.permutation(len(qids))]
            known, test, pool = perm[:100], perm[100:200], perm[200:]

            def run(cond, order, only_wrong=False):
                ans = {q: truth[q] for q in known}
                added = 0
                rows.append({"persona": p, "seed": seed, "cond": cond, "n": 0, **dict(zip(("top1", "top2"), test_acc(ans, test, truth, g)))})
                for k, q in enumerate(order):
                    if cond.startswith("피드백"):
                        c1, _ = hit(q, ans, truth, g)  # 클론이 먼저 예측하고, 사용자가 맞다/틀리다를 알려 줌
                        if cond == "피드백(전부)":
                            online.append({"persona": p, "seed": seed, "k": k, "correct": c1})
                        if only_wrong and c1:
                            continue
                    ans[q] = truth[q]
                    added += 1
                    if added % STEP == 0:
                        rows.append({"persona": p, "seed": seed, "cond": cond, "n": added,
                                     **dict(zip(("top1", "top2"), test_acc(ans, test, truth, g)))})
                return added

            run("피드백(전부)", pool)
            run("대조군(그냥 추가)", [pool[i] for i in rng.permutation(len(pool))])
            n_wrong = run("피드백(틀린 것만)", pool, only_wrong=True)
            run("대조군(같은 수 무작위)", [pool[i] for i in rng.permutation(len(pool))][:n_wrong])
    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "eval_feedback.csv", index=False, encoding="utf-8-sig")

    def fmt(d, col):
        return f"{d[col].mean():.3f} ± {d[col].std(ddof=1):.3f}" if len(d) > 1 else f"{d[col].mean():.3f}"

    md = ["# 피드백 시뮬레이션 (그래프만, API 없음)", "",
          f"페르소나마다 seed {SEEDS}: 아는 답 100 / 시험 100(피드백에 안 씀) / 피드백 풀 100. 값은 시험 100문항 정확도, seed 5개 평균 ± 표준편차.",
          "무작위 기준 top-1 0.25, top-2 0.50. 그래프만 쓰면 피드백은 '답이 하나 더 생기는 것'이라 대조군(그냥 추가)과 같아야 정상이다.", ""]
    for p in PERSONAS:
        d = res[res.persona == p]
        md += [f"## {p}", "", "| 추가된 답 수 | 피드백(전부) top-1 | 대조군 top-1 | 피드백(전부) top-2 | 대조군 top-2 |", "|---|---|---|---|---|"]
        for n in sorted(d.n.unique()):
            a, b = d[(d.cond == "피드백(전부)") & (d.n == n)], d[(d.cond == "대조군(그냥 추가)") & (d.n == n)]
            if len(a) == len(SEEDS):
                md.append(f"| {n} | {fmt(a, 'top1')} | {fmt(b, 'top1')} | {fmt(a, 'top2')} | {fmt(b, 'top2')} |")
        md += ["", "틀린 것만 피드백 vs 같은 수 무작위 추가 (모든 seed에 있는 개수까지):", "",
               "| 추가된 답 수 | 틀린 것만 top-1 | 무작위 top-1 | 틀린 것만 top-2 | 무작위 top-2 |", "|---|---|---|---|---|"]
        for n in sorted(d.n.unique()):
            a, b = d[(d.cond == "피드백(틀린 것만)") & (d.n == n)], d[(d.cond == "대조군(같은 수 무작위)") & (d.n == n)]
            if len(a) == len(SEEDS) and len(b) == len(SEEDS):
                md.append(f"| {n} | {fmt(a, 'top1')} | {fmt(b, 'top1')} | {fmt(a, 'top2')} | {fmt(b, 'top2')} |")
        o = pd.DataFrame([r for r in online if r["persona"] == p])
        o["window"] = o.k // 20
        w = o.groupby(["window", "seed"]).correct.mean().groupby("window")
        md += ["", "피드백 풀에서 클론이 그때그때 맞힌 비율 (20문항 구간, 피드백이 쌓이는 순서):", "",
               "| 구간 | 정확도 |", "|---|---|"]
        md += [f"| {i * 20 + 1}–{i * 20 + 20}번째 | {m:.3f} ± {s:.3f} |" for i, m, s in zip(w.mean().index, w.mean(), w.std())]
        md.append("")
    (OUT / "eval_feedback.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
