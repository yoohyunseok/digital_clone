"""정적 웹 데모(web/)가 읽을 데이터 파일을 만든다. API 호출 없음.

출력 (web/data/):
  questions.json  300문항: {qid, cat, title, q, opts[4]}  (노드 i = 문항 i//4, 선택지 i%4 — option_nodes.csv 순서)
  graph.json      엣지: flat [left, right, support×1000, opposite_a1×1000, ...] (정수), opp_t = opposite_a1 95 백분위
                  둘 다 0.001 미만인 엣지는 점수에 영향이 없어 뺀다. support − opposite_a1 공식은 clone_demo.py와 같다.
  sets.json       블라인드 평가 세트 40문항(카테고리별 층화, seed 42, 학습에 쓰지 않음)을 E1·E2 20개씩으로 나누고,
                  짧은 모드 50문항(평가 세트를 뺀 260문항에서 카테고리별 층화, seed 42).
                  세트는 미리 고정한 것이며 결과를 보고 바꾸지 않는다. 두 실사용자에게 같은 세트를 쓴다.
  sample_<이름>.json  페르소나 답(가상 인물, 시연·흐름 점검용). 이유 열과 흔들린답 파일은 넣지 않는다.

사용: python export_web_data.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_profile import OPP_PCT

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web/data"
SEED, N_EVAL, N_SHORT = 42, 40, 50


def stratified(qids, cats, n, rng):
    """카테고리 비율대로 n개 (최대 잔여 방식), 카테고리 안에서는 무작위."""
    df = pd.DataFrame({"qid": qids, "cat": cats})
    share = df.cat.value_counts() * n / len(df)
    k = np.floor(share).astype(int)
    for c in (share - k).sort_values(ascending=False, kind="stable").index[: n - k.sum()]:
        k[c] += 1
    out = []
    for c, m in k.items():
        pool = sorted(df.qid[df.cat == c])
        out += list(rng.choice(pool, m, replace=False))
    return sorted(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    nodes = pd.read_csv(ROOT / "data/interim/option_nodes.csv", encoding="utf-8-sig", keep_default_na=False)
    raw = pd.read_csv(ROOT / "data/raw/Aing_최종_질문.csv", encoding="utf-8-sig", keep_default_na=False)
    assert list(nodes.node_id[::4].str[:4]) == [f"q{i + 1:03d}" for i in range(300)]
    assert (nodes.option_letter.to_numpy() == np.tile(list("ABCD"), 300)).all()

    qs = []
    for i in range(300):
        rows = nodes.iloc[4 * i: 4 * i + 4]
        qs.append({"qid": rows.qid.iloc[0], "cat": rows.category.iloc[0], "title": raw["질문 제목"][i],
                   "q": rows.question.iloc[0], "opts": list(rows.option_text)})
    (OUT / "questions.json").write_text(json.dumps(qs, ensure_ascii=False), encoding="utf-8")

    edges = pd.read_csv(ROOT / "data/processed/option_edges.csv", encoding="utf-8-sig",
                        usecols=["left", "right", "support", "opposite_a1"])
    opp_t = float(np.percentile(edges.opposite_a1, OPP_PCT))
    idx = {n: i for i, n in enumerate(nodes.node_id)}
    s = np.rint(edges.support.to_numpy() * 1000).astype(int)
    a = np.rint(edges.opposite_a1.to_numpy() * 1000).astype(int)
    keep = (s > 0) | (a > 0)
    flat = np.stack([edges.left.map(idx).to_numpy()[keep], edges.right.map(idx).to_numpy()[keep], s[keep], a[keep]], 1)
    (OUT / "graph.json").write_text(json.dumps({"opp_t": round(opp_t, 4), "scale": 1000, "n_nodes": len(nodes),
                                                "edges": flat.ravel().tolist()}, separators=(",", ":")), encoding="utf-8")

    rng = np.random.default_rng(SEED)
    qids, cats = [q["qid"] for q in qs], [q["cat"] for q in qs]
    ev = stratified(qids, cats, N_EVAL, rng)
    ev_shuf = list(rng.permutation(ev))
    e1, e2 = sorted(ev_shuf[: N_EVAL // 2]), sorted(ev_shuf[N_EVAL // 2:])
    train = [(q, c) for q, c in zip(qids, cats) if q not in set(ev)]
    short = stratified([q for q, _ in train], [c for _, c in train], N_SHORT, rng)
    (OUT / "sets.json").write_text(json.dumps({"seed": SEED, "eval_E1": e1, "eval_E2": e2, "short": short},
                                              ensure_ascii=False, indent=1), encoding="utf-8")

    pers = pd.read_csv(ROOT / "data/raw/Aing_페르소나_답변.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    for name in ["김도윤", "박서연"]:
        ans = {q: c.strip() for q, c in zip(pers.qid, pers[f"{name}_선택"]) if c.strip()}
        (OUT / f"sample_{name}.json").write_text(json.dumps({"kind": "digital-clone-export", "version": 1, "name": name,
                                                             "note": "가상 페르소나 답 (시연용)", "answers": ans},
                                                            ensure_ascii=False), encoding="utf-8")
    print(f"questions 300, edges {keep.sum():,}/{len(edges):,} (opp_t {opp_t:.4f}), eval {len(e1)}+{len(e2)}, short {len(short)}")
    for f in sorted(OUT.iterdir()):
        print(f"  {f.name}: {f.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
