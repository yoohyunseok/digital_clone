"""레퍼런스 설계(클론 채팅)의 근거 선택 흐름을 LLM·Jev 호출 없이 재현하는 데모와 비교 실험.

흐름 (질문 하나):
  1. 검색: 그 사람이 고른 노드 중 대상 질문과 가까운 20개 (bge-m3 doc 임베딩 코사인).
     대상이 기존 질문(qNNN)이면 네 선택지 doc과의 코사인 최댓값, 자유 질문이면 질문 문장 임베딩과의 코사인.
  2. 1홉 확장: 고른 노드 중 대상 선택지와 support ≥ 0.2 또는 opposite_a1 ≥ 0.2인 엣지가 있는 노드를 더한다.
     후보가 50개를 넘으면 (검색 코사인 + 대상 선택지와의 |support − opposite_a1| 최댓값)이 큰 50개만 남긴다.
  3. (C, 미구현) Jev로 후보 재순위 — 비용 승인 전이라 실행하지 않는다 (--rerank 는 --allow-jev 가 있어도 아직 막혀 있음).
  4. 출력: 선택지 점수, 예측·2순위, 확신 구간(1·2위 점수 차 ≥1.0 높음, ≥0.3 보통, 그 밖 낮음), 근거·반대 근거.

비교 (--eval, 같은 질문에 대해 leave-one-out):
  A  임베딩만: 검색된 20개 노드의 선택지 문장 임베딩과 각 선택지 문장 임베딩의 코사인 합.
  B  A의 검색 + 1홉 확장 후보(최대 50개)만으로 Σ[support − opposite_a1].
  전체 그래프(참고): clone_demo.py 방식, 고른 노드 299개 전부로 Σ[support − opposite_a1].
  기준값(20, 0.2, 50, 확신 구간)은 미리 정한 고정값이며 페르소나 결과로 조정하지 않았다.
  표본: seed 42로 뽑은 60문항(두 페르소나 공통) + 300문항 전체. 흔들린답은 결과를 나눠 보는 데만 쓴다.

사용:
  python clone_chat_demo.py --persona 김도윤 --question q123
  python clone_chat_demo.py --persona 김도윤 --ask "친구가 돈을 빌려 달라고 하면?"   # 자유 질문 (bge-m3 로드)
  python clone_chat_demo.py --eval
출력(--eval): data/processed/demo/chat_ablation.csv, chat_ablation.md
"""
import argparse
import sys

import numpy as np
import pandas as pd

from clone_demo import OUT, PERSONAS, RAW, ROOT, load_answers, load_graph, predict as full_graph_predict

K_RETRIEVE, EDGE_T, CAP, SEED, N_SAMPLE = 20, 0.2, 50, 42, 60


def load_emb():
    return np.load(ROOT / "data/interim/embeddings.npy"), np.load(ROOT / "data/interim/embeddings_option.npy")


def candidates(opts, chosen, retr_sim, S, A, W):
    """검색 상위 K + 1홉 확장 → 최대 CAP개 (chosen의 인덱스 배열, 각 후보의 출처)."""
    top = chosen[np.argsort(-retr_sim)[:K_RETRIEVE]]
    hop_mask = ((S[np.ix_(opts, chosen)] >= EDGE_T) | (A[np.ix_(opts, chosen)] >= EDGE_T)).any(axis=0)
    hop = chosen[hop_mask]
    cand = np.union1d(top, hop)
    if len(cand) > CAP:
        sim = dict(zip(chosen, retr_sim))
        combined = np.array([sim[c] for c in cand]) + np.abs(W[np.ix_(opts, cand)]).max(axis=0)
        cand = cand[np.argsort(-combined)[:CAP]]
    src = {c: ("검색" if c in set(top) else "") + ("+1홉" if c in set(hop) else "") for c in cand}
    return top, cand, src


def run(qid, answers, g, emb, query_vec=None):
    """A·B 점수와 B의 후보를 돌려준다. query_vec가 있으면 자유 질문 검색."""
    nodes, idx, W, S, A, has = g
    doc, opt_emb = emb
    chosen = np.array([idx[n] for q, n in answers.items() if q != qid])
    opts = nodes.index[nodes.qid == qid].to_numpy()
    retr_sim = (doc[chosen] @ query_vec) if query_vec is not None else (doc[chosen] @ doc[opts].T).max(axis=1)
    top, cand, src = candidates(opts, chosen, retr_sim, S, A, W)
    score_a = (opt_emb[opts] @ opt_emb[top].T).sum(axis=1)
    score_b = W[np.ix_(opts, cand)].sum(axis=1)
    return opts, score_a, score_b, cand, src


def ranked(opts, scores, nodes):
    order = np.argsort(-scores)
    tie = np.isclose(scores[order[0]], scores[order[1]])
    return None if tie else nodes.node_id[opts[order[0]]], [nodes.node_id[o] for o in opts[order[:2]]]


def confidence(scores):
    s = np.sort(scores)
    m = s[-1] - s[-2]
    return "높음" if m >= 1.0 else ("보통" if m >= 0.3 else "낮음")


def show(spec, qid, ask, g, emb, answer=False, llm_pick=False, llm_backend=None):
    nodes, idx, W, S, A, has = g
    answers = load_answers(spec, nodes)
    query_vec = None
    if ask:
        from sentence_transformers import SentenceTransformer
        import json
        meta = json.loads((ROOT / "data/interim/embeddings_meta.json").read_text(encoding="utf-8"))
        model = SentenceTransformer(meta["model"], revision=meta["revision"], device="cpu")
        query_vec = model.encode([f"질문: {ask}"], normalize_embeddings=True)[0].astype(np.float32)
        qmax = pd.Series(emb[0] @ query_vec).groupby(nodes.qid).max()
        qid = qmax.idxmax()
        print(f"자유 질문: {ask}")
        print(f"※ 가장 가까운 기존 질문 {qid} (코사인 {qmax.max():.2f})으로 대신 답한다. 진짜 질문 정규화가 아니다.")
        answers = {q: n for q, n in answers.items() if q != qid}  # 대신 쓰는 질문의 답은 근거에서 뺀다
    opts, sa, sb, cand, src = run(qid, answers, g, emb, query_vec)
    pick, top2 = ranked(opts, sb, nodes)
    print(f"[{qid}] {nodes.question[opts[0]]}")
    print(f"근거 후보: {len(cand)}개 (검색 상위 {K_RETRIEVE} + 1홉, 최대 {CAP})\n")
    for o, b, a in sorted(zip(opts, sb, sa), key=lambda t: -t[1]):
        print(f"  {nodes.node_id[o]}  그래프 {b:+.2f}  임베딩 {a:.2f}  {nodes.option_text[o]}" + ("  ← 예측" if nodes.node_id[o] == pick else ""))
    actual = load_answers(spec, nodes).get(qid)
    print(f"\npredicted_choice: {pick or '근거 부족'}   top2: {', '.join(top2)}   confidence: {confidence(sb)}   실제 답: {actual or '없음'}")
    if pick:
        p = idx[pick]
        contrib = sorted(cand, key=lambda c: -W[p, c])
        print("\n근거 (예측 선택지를 밀어 준 답):")
        for c in [c for c in contrib if W[p, c] > 0][:5]:
            print(f"  {W[p, c]:+.2f} [{src[c]}] {nodes.node_id[c]}: {nodes.question[c][:36]}… → {nodes.option_text[c]}")
        print("반대 근거 (예측 선택지를 깎은 답):")
        for c in [c for c in contrib[::-1] if W[p, c] < 0][:3]:
            print(f"  {W[p, c]:+.2f} [{src[c]}] {nodes.node_id[c]}: {nodes.question[c][:36]}… → {nodes.option_text[c]}")
    if answer:
        final_answer(spec, ask or nodes.question[opts[0]], opts, cand, pick, confidence(sb), llm_pick, g, qid, llm_backend)


ANSWER_SCHEMA = {"type": "object", "properties": {
    "predicted_choice": {"type": "string", "enum": list("ABCD")},
    "confidence": {"type": "string", "enum": ["높음", "보통", "낮음"]},
    "answer": {"type": "string"},
    "evidence": {"type": "array", "items": {"type": "object", "properties": {"qid": {"type": "string"}, "why": {"type": "string"}},
                                            "required": ["qid", "why"]}},
    "counterevidence": {"type": "array", "items": {"type": "object", "properties": {"qid": {"type": "string"}, "why": {"type": "string"}},
                                                   "required": ["qid", "why"]}},
    "follow_up": {"type": "string"}},
    "required": ["predicted_choice", "confidence", "answer", "evidence", "counterevidence", "follow_up"]}
ANSWER_SYSTEM = ("너는 한 사람의 클론이다. 주어진 PROFILE과 '근거 답' 목록에 있는 내용만 써서, 그 사람이라면 어떻게 답할지 한국어 2~4문장으로 말한다. "
                 "evidence와 counterevidence에는 근거 답 목록의 질문 번호만 쓴다. 기록에 없는 성격·경험·감정을 지어내지 않는다. "
                 "follow_up에는 판단이 갈릴 만한 조건을 확인하는 짧은 되묻기 질문 하나를 쓴다.")
N_ANSWER_EVIDENCE = 10


def final_answer(spec, question, opts, cand, pick, conf, llm_pick, g, qid, llm_backend=None):
    """Gemini가 PROFILE.md + 근거 10개로 짧은 답을 쓴다. 선택은 그래프 점수(기본) 또는 --llm-pick이면 Gemini."""
    import json
    from pathlib import Path
    from llm_client import get_llm
    nodes, idx, W = g[0], g[1], g[2]
    prof = ROOT / "data/processed/profile" / Path(spec).stem / "PROFILE.md"
    if not prof.exists():
        sys.exit(f"{prof} 가 없습니다. build_profile.py → write_profile_md.py 를 먼저 실행하세요.")
    top = cand[np.argsort(-np.abs(W[np.ix_(opts, cand)]).max(axis=0))[:N_ANSWER_EVIDENCE]]
    ev_ids = {nodes.qid[c] for c in top}
    lines = [prof.read_text(encoding="utf-8"), "", "## 근거 답"]
    lines += [f"- {nodes.qid[c]}: {nodes.question[c][:80]} → 고른 선택: {nodes.option_text[c]}" for c in top]
    lines += ["", "## 질문", question] + [f"{l}. {nodes.option_text[o]}" for l, o in zip("ABCD", opts)]
    if not llm_pick and pick:
        lines += ["", f"선택은 이미 정해졌다: {pick[-1]} (확신 {conf}). predicted_choice와 confidence는 이 값을 그대로 쓰고, 그 이유를 근거 답으로 설명하라."]
    prompt = "\n".join(lines)
    gem = get_llm(llm_backend)
    for _ in range(3):
        out, _ = gem.json(prompt, ANSWER_SCHEMA, system=ANSWER_SYSTEM)
        bad = [e["qid"] for e in out["evidence"] + out["counterevidence"] if e["qid"] not in ev_ids]
        if not bad:
            break
        prompt += f"\n\n이전 답이 근거 목록에 없는 번호 {bad}를 인용했다. 목록에 있는 번호만 쓰라."
    else:
        sys.exit(f"근거 인용 검사 실패: {bad}")
    if not llm_pick and pick:
        out["predicted_choice"], out["confidence"] = pick[-1], conf
    print(f"\n=== 클론 답변 (LLM {gem.model}, 선택: {'LLM' if llm_pick else '그래프 점수'}) ===")
    if qid in load_answers(spec, nodes):
        print("※ 이 PROFILE.md는 이 질문의 실제 답까지 포함해 만들어졌다(시연용). 평가는 eval_profile.py의 fold 프로필로 한다.")
    print(json.dumps(out, ensure_ascii=False, indent=1))


def evaluate(g, emb):
    nodes = g[0]
    shaken = pd.read_csv(RAW / "Aing_답변_채점용_흔들린답.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    shaken_q = set(zip(shaken["페르소나"], shaken.qid))
    sample = set(np.random.default_rng(SEED).choice(sorted(nodes.qid.unique()), N_SAMPLE, replace=False))
    rows = []
    for p in PERSONAS:
        ans = load_answers(p, nodes)
        for q, actual in ans.items():
            opts, sa, sb, cand, _ = run(q, ans, g, emb)
            _, sf, _, _, _ = full_graph_predict(q, ans, nodes, g[1], g[2], g[5])
            for method, sc in (("A 임베딩만", sa), ("B A+그래프", sb), ("전체 그래프 (참고)", sf)):
                pick, top2 = ranked(opts, sc, nodes)
                rows.append({"persona": p, "qid": q, "in_sample60": q in sample, "shaken": (p, q) in shaken_q,
                             "method": method, "actual": actual, "pick": pick or "", "top1": pick == actual,
                             "top2": actual in top2, "n_candidates": len(cand)})
    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "chat_ablation.csv", index=False, encoding="utf-8-sig")

    md = ["# 레퍼런스형 근거 선택: 비교 실험 (Jev 재순위 없음)", "",
          f"leave-one-out. 무작위 기준 top-1 25%, top-2 50%. 60문항 표본은 seed {SEED}로 뽑았고 두 페르소나에 같은 문항을 쓴다.",
          f"B의 평균 근거 후보 수: {res[res.method == 'B A+그래프'].n_candidates.mean():.1f}개. C(Jev 재순위)는 비용 승인 전이라 돌리지 않았다.", "",
          "| 페르소나 | 범위 | 방법 | n | top-1 | top-2 |", "|---|---|---|---|---|---|"]
    for p in PERSONAS:
        for scope, d0 in (("60문항 표본", res[res.in_sample60]), ("300문항 전체", res), ("흔들리지 않은 문항", res[~res.shaken]),
                          ("흔들린 문항", res[res.shaken])):
            for m, d in d0[d0.persona == p].groupby("method", sort=False):
                md.append(f"| {p} | {scope} | {m} | {len(d)} | {d.top1.mean():.3f} | {d.top2.mean():.3f} |")
    (OUT / "chat_ablation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--persona", help="김도윤 / 박서연 또는 답 CSV 경로 (question_id, choice)")
    ap.add_argument("--question", help="기존 질문 id (예: q123). 그 질문의 답은 근거에서 뺀다")
    ap.add_argument("--ask", help="자유 질문 문장")
    ap.add_argument("--eval", action="store_true", help="A/B/전체 그래프 비교")
    ap.add_argument("--rerank", action="store_true", help="C: Jev 재순위 (아직 막혀 있음)")
    ap.add_argument("--allow-jev", action="store_true", help="Jev 유료 호출 허용")
    ap.add_argument("--answer", action="store_true", help="Gemini가 PROFILE.md + 근거로 짧은 답을 쓴다")
    ap.add_argument("--llm", help="gemini | local (기본: .env의 LLM_BACKEND)")
    ap.add_argument("--llm-pick", action="store_true", help="--answer에서 선택도 Gemini가 한다 (기본은 그래프 점수)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    if args.rerank:
        sys.exit("Jev 재순위(C)는 비용 승인 전이라 구현·실행하지 않았다." if args.allow_jev
                 else "Jev 재순위는 유료 호출이다. --allow-jev 가 필요하다 (현재는 승인 전이라 구현되어 있지 않음).")
    g, emb = load_graph(), load_emb()
    if args.eval:
        evaluate(g, emb)
    elif args.persona and (args.question or args.ask):
        show(args.persona, args.question, args.ask, g, emb, args.answer, args.llm_pick, args.llm)
    else:
        ap.error("--eval 또는 --persona 와 (--question 또는 --ask) 를 주세요")


if __name__ == "__main__":
    main()
