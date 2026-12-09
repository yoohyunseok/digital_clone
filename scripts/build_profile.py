"""한 사람의 답을 공통 그래프에 투영해 구조화된 프로필(profile.json)을 만든다. API 호출 없음, 문장 없음.

규칙 (고정값, 페르소나 결과로 조정하지 않음. check_persona_projection.py와 같은 방식):
  성향(tendencies): 고른 노드끼리 support ≥ 0.5 인 엣지로 그래프를 만들고 Louvain(seed 42) 군집 중 크기 ≥ 3.
      근거 = 군집 안 support 합(가중 연결도)이 큰 노드 상위 6개. 모든 군집 노드의 질문 번호도 함께 남긴다.
  긴장(tensions): 고른 노드 쌍 중 opposite_a1 ≥ 전체 엣지 opposite_a1의 95 백분위. 값이 큰 순서로 최대 15쌍.
      → "조건·예외" 후보. 두 질문 번호를 함께 남긴다.
  미확인(unconfirmed): support ≥ 0.5 연결도 긴장도 없는 노드. 카테고리별로 묶는다.
흔들린답 파일과 페르소나 정의 문서는 쓰지 않는다.

사용: python build_profile.py --persona 김도윤        → data/processed/profile/김도윤/profile.json
      python build_profile.py --persona answers.csv --name 홍길동
"""
import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from clone_demo import load_answers

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/profile"
SUPPORT_T, OPP_PCT, MIN_CLUSTER, N_EVIDENCE, N_TENSION, SEED = 0.5, 95, 3, 6, 15, 42


def load():
    nodes = pd.read_csv(ROOT / "data/interim/option_nodes.csv", encoding="utf-8-sig", keep_default_na=False)
    edges = pd.read_csv(ROOT / "data/processed/option_edges.csv", encoding="utf-8-sig",
                        usecols=["left", "right", "support", "opposite_a1"])
    return nodes, edges


def item(nid, info):
    return {"qid": info.qid[nid], "node_id": nid, "category": info.category[nid],
            "question": info.question[nid], "chosen": info.option_text[nid]}


def build_profile(answers, nodes, edges, exclude=()):
    """answers {qid: node_id}, exclude: 빼고 만들 질문 번호(평가용)."""
    info = nodes.set_index("node_id")
    chosen = [n for q, n in sorted(answers.items()) if q not in set(exclude)]
    cset = set(chosen)
    pe = edges[edges.left.isin(cset) & edges.right.isin(cset)]
    opp_t = float(np.percentile(edges.opposite_a1, OPP_PCT))

    G = nx.Graph()
    G.add_nodes_from(chosen)
    G.add_weighted_edges_from(pe.loc[pe.support >= SUPPORT_T, ["left", "right", "support"]].itertuples(index=False))
    comms = sorted(nx.community.louvain_communities(G, weight="weight", seed=SEED), key=lambda c: (-len(c), min(c)))
    tendencies = []
    for c in comms:
        if len(c) < MIN_CLUSTER:
            continue
        c = sorted(c)  # 집합 순서(해시)에 따라 동점 순서가 바뀌지 않게
        sub = G.subgraph(c)
        ranked = sorted(c, key=lambda n: (-sub.degree(n, weight="weight"), n))
        cats = pd.Series([info.category[n] for n in c]).value_counts().sort_index().sort_values(ascending=False, kind="stable")
        tendencies.append({"id": f"T{len(tendencies) + 1}", "size": len(c),
                           "categories": cats.head(3).to_dict(),
                           "evidence": [dict(item(n, info), internal_support=round(sub.degree(n, weight="weight"), 2))
                                        for n in ranked[:N_EVIDENCE]],
                           "all_qids": sorted(info.qid[n] for n in c)})

    tens = pe[pe.opposite_a1 >= opp_t].sort_values("opposite_a1", ascending=False).head(N_TENSION)
    tensions = [{"id": f"C{i + 1}", "opposite_a1": round(r.opposite_a1, 3), "a": item(r.left, info), "b": item(r.right, info)}
                for i, r in enumerate(tens.itertuples())]

    in_tension = set(pe.loc[pe.opposite_a1 >= opp_t, "left"]) | set(pe.loc[pe.opposite_a1 >= opp_t, "right"])
    iso = [n for n in chosen if G.degree(n) == 0 and n not in in_tension]
    by_cat = {}
    for n in iso:
        by_cat.setdefault(info.category[n], []).append(item(n, info))
    unconfirmed = [{"category": k, "count": len(v), "total_in_category": int(sum(info.category[n] == k for n in chosen)),
                    "items": v} for k, v in sorted(by_cat.items(), key=lambda t: -len(t[1]))]

    return {"n_answers": len(chosen), "excluded_qids": sorted(exclude),
            "rules": {"support_threshold": SUPPORT_T, "tension": f"opposite_a1 >= p{OPP_PCT} ({opp_t:.3f})",
                      "min_cluster": MIN_CLUSTER, "louvain_seed": SEED},
            "tendencies": tendencies, "tensions": tensions, "unconfirmed": unconfirmed}


def allowed_ids(profile):
    """프로필에 근거로 들어 있는 질문 번호 전체 (인용 검사용)."""
    ids = set()
    for t in profile["tendencies"]:
        ids |= {e["qid"] for e in t["evidence"]} | set(t["all_qids"])
    for c in profile["tensions"]:
        ids |= {c["a"]["qid"], c["b"]["qid"]}
    for u in profile["unconfirmed"]:
        ids |= {i["qid"] for i in u["items"]}
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--persona", required=True, help="김도윤 / 박서연 또는 답 CSV (question_id, choice)")
    ap.add_argument("--name", help="CSV일 때 저장 폴더 이름")
    args = ap.parse_args()
    nodes, edges = load()
    prof = build_profile(load_answers(args.persona, nodes), nodes, edges)
    name = args.name or Path(args.persona).stem
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "profile.json").write_text(json.dumps(prof, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{name}: 성향 {len(prof['tendencies'])}개 {[t['size'] for t in prof['tendencies']]}, "
          f"긴장 {len(prof['tensions'])}쌍, 미확인 {sum(u['count'] for u in prof['unconfirmed'])}개 → {out / 'profile.json'}")


if __name__ == "__main__":
    main()
