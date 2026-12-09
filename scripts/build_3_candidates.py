"""3단계-b: 코사인 유사도 → 노드별 top-K 후보(두 기준의 합집합) → 중복 제거.

두 기준:
  doc    : "질문: … / 선택지: …" 임베딩, 노드별 top-K_DOC  (같은 딜레마를 다룬 쌍을 잘 잡음)
  option : 선택지 문장만 임베딩,        노드별 top-K_OPT  (상황은 달라도 판단 기준이 같은 쌍을 보완)
규칙: 같은 질문의 선택지끼리는 제외, (A,B)/(B,A)는 한 쌍(left < right)으로 합침.

입력: data/interim/option_nodes.csv, embeddings.npy, embeddings_option.npy, embeddings_meta.json
출력: data/interim/candidate_pairs.csv
        left, right, left_qid, right_qid,
        cosine           (doc 임베딩 코사인, option_edges의 cosine으로 쓰는 값)
        cosine_option    (선택지 문장만 임베딩 코사인)
        doc_rank_from_left/right, opt_rank_from_left/right  (각 노드 기준 순위, top-K 밖이면 빈 값)
        source           (doc / option / both)
        same_option_text (두 선택지 문장이 완전히 같으면 True)
      data/interim/candidates_diagnostics.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data/interim"
K_DOC = 50
K_OPT = 25


def topk_ranks(sim, same_q, k):
    """노드별 top-k (같은 질문 제외). {(a,b): (rank_from_a, rank_from_b)} with a<b by index."""
    masked = np.where(same_q, -np.inf, sim)
    order = np.argsort(-masked, axis=1)[:, :k]
    out = {}
    for i in range(sim.shape[0]):
        for rank, j in enumerate(order[i], start=1):
            a, b = (i, j) if i < j else (j, i)
            r = out.setdefault((a, b), [None, None])
            r[0 if i == a else 1] = rank
    return out


def main():
    nodes = pd.read_csv(INTERIM / "option_nodes.csv", encoding="utf-8-sig", keep_default_na=False)
    emb = np.load(INTERIM / "embeddings.npy")
    emb_opt = np.load(INTERIM / "embeddings_option.npy")
    meta = json.loads((INTERIM / "embeddings_meta.json").read_text(encoding="utf-8"))
    assert meta["node_ids"] == nodes["node_id"].tolist(), "임베딩 순서와 노드 순서가 다름"
    assert nodes["node_id"].is_monotonic_increasing  # 인덱스 순서 = node_id 순서 → left < right

    ids = nodes["node_id"].to_numpy()
    qids = nodes["qid"].to_numpy()
    texts = nodes["option_text"].to_numpy()
    sim = emb @ emb.T
    sim_opt = emb_opt @ emb_opt.T
    same_q = qids[:, None] == qids[None, :]

    doc = topk_ranks(sim, same_q, K_DOC)
    opt = topk_ranks(sim_opt, same_q, K_OPT)

    rows = []
    for a, b in sorted(set(doc) | set(opt)):
        d, o = doc.get((a, b), [None, None]), opt.get((a, b), [None, None])
        rows.append({
            "left": ids[a], "right": ids[b], "left_qid": qids[a], "right_qid": qids[b],
            "cosine": round(float(sim[a, b]), 6),
            "cosine_option": round(float(sim_opt[a, b]), 6),
            "doc_rank_from_left": d[0], "doc_rank_from_right": d[1],
            "opt_rank_from_left": o[0], "opt_rank_from_right": o[1],
            "source": "both" if (a, b) in doc and (a, b) in opt else ("doc" if (a, b) in doc else "option"),
            "same_option_text": bool(texts[a] == texts[b]),
        })
    cand = pd.DataFrame(rows)
    for c in ["doc_rank_from_left", "doc_rank_from_right", "opt_rank_from_left", "opt_rank_from_right"]:
        cand[c] = cand[c].astype("Int64")
    cand.to_csv(INTERIM / "candidate_pairs.csv", index=False, encoding="utf-8-sig")

    # ---- 진단 ----
    iu = np.triu_indices(len(ids), k=1)
    sq = same_q[iu]
    pct = lambda x: {p: round(float(np.percentile(x, p)), 4) for p in (5, 25, 50, 75, 95)}
    cos_stats = lambda s: {
        "same_question_mean": round(float(s[iu][sq].mean()), 4),
        "cross_question_mean": round(float(s[iu][~sq].mean()), 4),
    }
    combos = cand.groupby(["left_qid", "right_qid"]).size()
    cat = nodes.set_index("node_id")["category"]

    same_text = [{
        "text": texts[np.where(ids == r.left)[0][0]], "left": r.left, "right": r.right,
        "cosine": r.cosine, "cosine_option": r.cosine_option, "source": r.source,
    } for r in cand[cand.same_option_text].itertuples()]

    diag = {
        "embedding_model": f"{meta['model']}@{meta['revision']}",
        "k_doc": K_DOC, "k_option": K_OPT,
        "n_nodes": len(ids),
        "n_candidate_pairs": len(cand),
        "by_source": cand["source"].value_counts().to_dict(),
        "cosine_doc": cos_stats(sim),
        "cosine_option": cos_stats(sim_opt),
        "candidate_cosine_doc": pct(cand.cosine),
        "same_category_share": round(float((cand.left.map(cat) == cand.right.map(cat)).mean()), 4),
        "same_category_share_by_source": {
            s: round(float((g.left.map(cat) == g.right.map(cat)).mean()), 4) for s, g in cand.groupby("source")},
        "question_pairs_with_candidates": int(len(combos)),
        "combos_per_question_pair": {int(k): int(v) for k, v in combos.value_counts().sort_index().items()},
        "candidate_degree": pct(pd.concat([cand.left, cand.right]).value_counts().reindex(ids, fill_value=0).to_numpy()),
        "same_option_text_pairs": same_text,
    }
    (INTERIM / "candidates_diagnostics.json").write_text(
        json.dumps(diag, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(diag, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
