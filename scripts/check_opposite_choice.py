"""반대 엣지 선택(opposite vs opposite_a1)을 데모 성능으로 다시 비교한다 (API 호출 없음).

배경: opposite_a1은 사람 라벨 100쌍으로 골랐는데, 그 라벨은 예비 라벨(라벨러 1명, 기준 숙지 전)이라 믿기 어렵다.
그래서 clone_demo의 전체 그래프 leave-one-out으로 세 점수를 비교한다.
  - support − opposite
  - support − opposite_a1   (현재 기본값)
  - support만               (참고용)
같은 300문항에서 짝지어 비교(정확 McNemar). 흔들린답 파일은 쓰지 않는다.
주의: 평가에 쓰는 가상 페르소나 두 명으로 고르는 것이라 따로 떼어 둔 검증 세트가 없다 → 약한 잠정 선택.
'근거 부족'(엣지 없음 또는 1·2위 동점)은 top-1에서 틀린 것으로 센다(clone_demo와 같음).

사용: python check_opposite_choice.py
출력: data/processed/demo/opposite_choice.{csv,md}
"""
import sys
from math import comb

import numpy as np
import pandas as pd

from clone_demo import OUT, PERSONAS, ROOT, load_answers, wilson

METHODS = ["support − opposite", "support − opposite_a1", "support만"]


def matrices():
    nodes = pd.read_csv(ROOT / "data/interim/option_nodes.csv", encoding="utf-8-sig", keep_default_na=False)
    e = pd.read_csv(ROOT / "data/processed/option_edges.csv", encoding="utf-8-sig",
                    usecols=["left", "right", "support", "opposite", "opposite_a1"])
    idx = {n: i for i, n in enumerate(nodes.node_id)}
    li, ri = e.left.map(idx).to_numpy(), e.right.map(idx).to_numpy()
    n = len(nodes)
    out = {}
    for name, v in zip(METHODS, (e.support - e.opposite, e.support - e.opposite_a1, e.support)):
        M = np.zeros((n, n))
        M[li, ri] = M[ri, li] = v.to_numpy()
        out[name] = M
    has = np.zeros((n, n), bool)
    has[li, ri] = has[ri, li] = True
    return nodes, idx, out, has


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    nodes, idx, Ms, has = matrices()
    rows = []
    for p in PERSONAS:
        ans = load_answers(p, nodes)
        for q, actual in ans.items():
            chosen = np.array([idx[x] for qq, x in ans.items() if qq != q])
            opts = nodes.index[nodes.qid == q].to_numpy()
            no_edge = has[np.ix_(opts, chosen)].sum() == 0
            for m, M in Ms.items():
                s = M[np.ix_(opts, chosen)].sum(axis=1)
                order = np.argsort(-s, kind="stable")
                ids = list(nodes.node_id[opts[order]])
                abstain = no_edge or np.isclose(s[order[0]], s[order[1]])
                rows.append({"persona": p, "qid": q, "method": m, "actual": actual,
                             "top1": (not abstain) and ids[0] == actual,
                             "top2": (not no_edge) and actual in ids[:2]})
    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "opposite_choice.csv", index=False, encoding="utf-8-sig")

    md = ["# 반대 엣지 선택: opposite vs opposite_a1 (데모 성능)", "",
          "clone_demo 전체 그래프 leave-one-out, 페르소나별 300문항. 무작위 top-1 25%, top-2 50%. 괄호는 Wilson 95% CI.",
          "**주의:** 평가용 가상 페르소나 두 명으로 고른 것이라 따로 떼어 둔 검증 세트가 없다. 약한 잠정 선택이다. 흔들린답 파일은 쓰지 않았다.", "",
          "| 페르소나 | 방법 | n | top-1 | top-2 |", "|---|---|---|---|---|"]
    for (p, m), d in res.groupby(["persona", "method"], sort=False):
        cells = []
        for k in ("top1", "top2"):
            c, n = int(d[k].sum()), len(d)
            lo, hi = wilson(c, n)
            cells.append(f"{c / n:.3f} ({lo:.2f}–{hi:.2f})")
        md.append(f"| {p} | {m} | {len(d)} | {cells[0]} | {cells[1]} |")
    md += ["", "짝지은 비교 (같은 문항, 정확 McNemar 양측): opposite_a1만 맞힘 / opposite만 맞힘 / p", "",
           "| 페르소나 | 지표 | a1만 맞힘 | opposite만 맞힘 | p |", "|---|---|---|---|---|"]
    for p in PERSONAS + ["두 명 합계"]:
        d = res if p == "두 명 합계" else res[res.persona == p]
        w = d.pivot_table(index=["persona", "qid"], columns="method", values=["top1", "top2"], aggfunc="first")
        for k in ("top1", "top2"):
            a1, op = w[(k, METHODS[1])].astype(bool), w[(k, METHODS[0])].astype(bool)
            b, c = int((a1 & ~op).sum()), int((op & ~a1).sum())
            md.append(f"| {p} | {k.replace('top', 'top-')} | {b} | {c} | {mcnemar(b, c):.3f} |")
    md += ["", "판정 기준(미리 정함): 짝지은 비교가 유의(p<0.05)하고 두 페르소나 방향이 같을 때만 기본값을 바꾼다. 아니면 opposite_a1 유지."]
    (OUT / "opposite_choice.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
