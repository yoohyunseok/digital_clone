"""6단계: 페르소나 선택을 공통 그래프에 투영해 확인한다.

페르소나 답변은 여기서만 쓴다(공통 그래프 생성에는 쓰지 않음).
흔들린답 파일은 '흔들린 문항' 비교에만 쓴다.

투영: 페르소나가 고른 300개 노드끼리의 option_edges만 가져온다(원칙: 미선택 ≠ 비선호 → 안 고른 노드는 쓰지 않음).
  군집 : support >= SUPPORT_T 인 엣지로 만든 그래프의 Louvain 군집(가중치 support, seed 고정)
  긴장 : opposite >= 전체 엣지 opposite의 95 백분위 (opposite 값이 전반적으로 낮아 절대값 대신 순위 기준)
기준선: 문항마다 무작위로 하나씩 고른 가상 응답 1,000세트와 비교(투영이 무작위보다 더 응집되는가).
흔들린 문항: 노드별 support 연결 수·합, 긴장 엣지 수, 고립 여부를 나머지 노드와 비교(순열 검정).

출력: data/processed/projection/{persona}_edges.csv, _nodes.csv, _tensions.csv, shaken_nodes.csv, summary.json
"""
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUT = ROOT / "data/processed/projection"
PERSONAS = ["김도윤", "박서연"]
SUPPORT_T = 0.5
OPP_PCT = 95
SEED = 42
N_RANDOM = 1000


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    nodes = pd.read_csv(ROOT / "data/interim/option_nodes.csv", encoding="utf-8-sig", keep_default_na=False)
    edges = pd.read_csv(ROOT / "data/processed/option_edges.csv", encoding="utf-8-sig")
    answers = pd.read_csv(RAW / "Aing_페르소나_답변.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    shaken = pd.read_csv(RAW / "Aing_답변_채점용_흔들린답.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    shaken["node_id"] = shaken["qid"] + "_" + shaken["선택"].str[0]

    opp_t = float(np.percentile(edges.opposite, OPP_PCT))
    info = nodes.set_index("node_id")[["qid", "category", "option_text"]]
    rng = np.random.default_rng(SEED)

    # 무작위 기준선용: 노드 인덱스
    idx = {n: i for i, n in enumerate(nodes.node_id)}
    li, ri = edges.left.map(idx).to_numpy(), edges.right.map(idx).to_numpy()
    sup, opp = edges.support.to_numpy(), edges.opposite.to_numpy()
    q_nodes = nodes.groupby("qid").apply(lambda g: g.index.to_numpy()).to_list()

    def proj_stats(mask):
        m = mask[li] & mask[ri]
        return {"n_edges": int(m.sum()), "mean_support": float(sup[m].mean()),
                "n_support_edges": int((sup[m] >= SUPPORT_T).sum()), "n_tension_edges": int((opp[m] >= opp_t).sum())}

    rand = []
    for _ in range(N_RANDOM):
        mask = np.zeros(len(nodes), bool)
        mask[[rng.choice(q) for q in q_nodes]] = True
        rand.append(proj_stats(mask))
    rand = pd.DataFrame(rand)

    summary = {"support_threshold": SUPPORT_T, "tension_threshold": round(opp_t, 4),
               "tension_rule": f"opposite >= p{OPP_PCT} of all edges", "personas": {}}
    shaken_rows = []

    for p in PERSONAS:
        chosen = (answers.qid + "_" + answers[f"{p}_선택"]).tolist()
        assert len(chosen) == 300 and set(chosen) <= set(info.index)
        cset = set(chosen)
        mask = np.zeros(len(nodes), bool)
        mask[[idx[c] for c in chosen]] = True
        st = proj_stats(mask)
        st["random_percentile"] = {k: float((rand[k] < st[k]).mean() * 100) for k in st}

        pe = edges[edges.left.isin(cset) & edges.right.isin(cset)].copy()
        pe["L"] = pe.left.map(info.option_text)
        pe["R"] = pe.right.map(info.option_text)
        pe.to_csv(OUT / f"{p}_edges.csv", index=False, encoding="utf-8-sig")

        # 군집
        G = nx.Graph()
        G.add_nodes_from(chosen)
        G.add_weighted_edges_from(pe.loc[pe.support >= SUPPORT_T, ["left", "right", "support"]].itertuples(index=False))
        comms = nx.community.louvain_communities(G, weight="weight", seed=SEED)
        comms = sorted(comms, key=len, reverse=True)
        cl = {n: i for i, c in enumerate(comms) for n in c}

        tens = pe[pe.opposite >= opp_t].sort_values("opposite", ascending=False)
        tens.to_csv(OUT / f"{p}_tensions.csv", index=False, encoding="utf-8-sig")
        tcount = pd.concat([tens.left, tens.right]).value_counts()

        nd = info.loc[chosen].copy()
        nd["cluster"] = [cl[n] if G.degree(n) > 0 else -1 for n in chosen]  # -1 = support 연결 없음
        nd["support_degree"] = [G.degree(n) for n in chosen]
        nd["support_strength"] = [G.degree(n, weight="weight") for n in chosen]
        nd["tension_count"] = [int(tcount.get(n, 0)) for n in chosen]
        nd["isolated"] = (nd.support_degree == 0) & (nd.tension_count == 0)
        nd["shaken"] = nd.index.isin(shaken.loc[shaken["페르소나"] == p, "node_id"])
        nd.index.name = "node_id"
        nd.to_csv(OUT / f"{p}_nodes.csv", encoding="utf-8-sig")

        # 흔들린 문항 비교 (순열 검정, 단측: 흔들린 쪽이 support는 더 낮고 긴장은 더 많은가)
        cmp = {}
        for col, side in [("support_degree", "less"), ("support_strength", "less"),
                          ("tension_count", "greater"), ("isolated", "greater")]:
            x = nd[col].astype(float).to_numpy()
            s = nd.shaken.to_numpy()
            obs = x[s].mean() - x[~s].mean()
            perm = np.array([(lambda sh: x[sh].mean() - x[~sh].mean())(rng.permutation(s)) for _ in range(10000)])
            pval = (perm <= obs).mean() if side == "less" else (perm >= obs).mean()
            cmp[col] = {"shaken_mean": round(float(x[s].mean()), 3), "other_mean": round(float(x[~s].mean()), 3),
                        "p_one_sided": round(float(pval), 4), "alternative": side}
        for n in nd.index[nd.shaken]:
            t = tens[(tens.left == n) | (tens.right == n)]
            partners = [(r.right if r.left == n else r.left) for r in t.itertuples()]
            shaken_rows.append({"persona": p, "node_id": n, **nd.loc[n].to_dict(),
                                "tension_partners": "; ".join(f"{q}({info.option_text[q]})" for q in partners[:5])})

        summary["personas"][p] = {
            "projection": st,
            "n_clusters_size>=3": sum(len(c) >= 3 for c in comms),
            "cluster_sizes": [len(c) for c in comms if len(c) >= 3],
            "n_nodes_without_support_edge": int((nd.support_degree == 0).sum()),
            "n_isolated": int(nd.isolated.sum()),
            "n_tension_edges": len(tens),
            "shaken_vs_other": cmp,
        }

    summary["random_baseline_mean"] = rand.mean().round(3).to_dict()
    pd.DataFrame(shaken_rows).to_csv(OUT / "shaken_nodes.csv", index=False, encoding="utf-8-sig")
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
