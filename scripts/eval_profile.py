"""프로필이 예측에 도움이 되는지 5-fold로 비교한다 (페르소나마다, seed 42로 300문항을 60개씩 5묶음).

각 fold: 나머지 240개 답만으로 profile.json + PROFILE.md(Gemini)를 만들고, 가린 60개를 예측한다.
  B          clone_chat_demo의 B: 검색 20 + 1홉 후보(최대 50)로 Σ[support − opposite_a1]
  B+프로필    B 점수 + Σ support(e, o), e = 프로필 성향 군집의 근거 노드(군집마다 상위 6개). 미리 정한 고정 공식.
  B+프로필+LLM Gemini가 PROFILE.md + 근거 10개(B 후보 중 네 선택지와의 |support − opposite_a1| 최댓값이 큰 순)
             + 질문·선택지를 보고 1·2순위를 고른다. 그래프 점수는 주지 않는다.
공식·기준값은 결과를 보고 바꾸지 않았다. 흔들린답은 결과를 나눠 보는 데만 쓴다.
--no-llm: Gemini 없이 B와 B+프로필(규칙)만 (PROFILE.md도 만들지 않음).
출력: data/processed/profile/ablation.csv, ablation.md, folds/<페르소나>/fold<k>/PROFILE.md
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from build_profile import OUT, build_profile
from clone_chat_demo import load_emb, ranked, run
from clone_demo import PERSONAS, RAW, load_answers, load_graph, wilson
from gemini_client import PRICE_IN, PRICE_OUT, Gemini
from write_profile_md import write_profile

N_FOLDS, SEED, N_LLM_EVIDENCE, WORKERS = 5, 42, 10, 8
LETTERS = "ABCD"
PICK_SCHEMA = {"type": "object", "properties": {"first": {"type": "string", "enum": list(LETTERS)},
                                                "second": {"type": "string", "enum": list(LETTERS)}},
               "required": ["first", "second"]}
PICK_SYSTEM = ("너는 한 사람의 클론이다. 아래 프로필과 그 사람이 실제로 고른 답만 근거로, 새 질문에서 그 사람이 고를 선택지를 예측한다. "
               "일반적인 정답이나 너의 선호가 아니라 이 사람의 기록이 가리키는 쪽을 고른다. first는 가장 가능성 높은 선택, second는 그다음.")


def llm_prompt(profile_md, evid, q_text, opt_texts):
    lines = [profile_md, "", "## 관련 있는 실제 답"]
    lines += [f"- {e['qid']}: {e['question'][:80]} → 고른 선택: {e['chosen']}" for e in evid]
    lines += ["", "## 새 질문", q_text] + [f"{l}. {t}" for l, t in zip(LETTERS, opt_texts)]
    return "\n".join(lines)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    no_llm = "--no-llm" in sys.argv
    g, emb = load_graph(), load_emb()
    nodes, idx, W, S, A, has = g
    edges = pd.read_csv(OUT.parents[1] / "processed/option_edges.csv", encoding="utf-8-sig",
                        usecols=["left", "right", "support", "opposite_a1"])
    shaken = pd.read_csv(RAW / "Aing_답변_채점용_흔들린답.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    shaken_q = set(zip(shaken["페르소나"], shaken.qid))
    gem = None if no_llm else Gemini()
    rows = []
    for p in PERSONAS:
        ans = load_answers(p, nodes)
        qids = np.random.default_rng(SEED).permutation(sorted(ans))
        for k in range(N_FOLDS):
            fold = set(qids[k * 60:(k + 1) * 60])
            train = {q: n for q, n in ans.items() if q not in fold}
            prof = build_profile(ans, nodes, edges, exclude=fold)
            md, attempts = "", 0
            if not no_llm:
                _, md, attempts = write_profile(prof, gem)
            d = OUT / "folds" / p / f"fold{k + 1}"
            d.mkdir(parents=True, exist_ok=True)
            if md:
                (d / "PROFILE.md").write_text(md, encoding="utf-8")
            (d / "profile.json").write_text(json.dumps(prof, ensure_ascii=False, indent=1), encoding="utf-8")
            ev_nodes = np.array([idx[e["node_id"]] for t in prof["tendencies"] for e in t["evidence"]])

            jobs = []
            for q in sorted(fold):
                opts, _, sb, cand, _ = run(q, train, g, emb)
                sr = sb + S[np.ix_(opts, ev_nodes)].sum(axis=1)
                strength = np.abs(W[np.ix_(opts, cand)]).max(axis=0)
                top = cand[np.argsort(-strength)[:N_LLM_EVIDENCE]]
                evid = [{"qid": nodes.qid[c], "question": nodes.question[c], "chosen": nodes.option_text[c]} for c in top]
                prompt = llm_prompt(md, evid, nodes.question[opts[0]], [nodes.option_text[o] for o in opts])
                jobs.append((q, opts, sb, sr, prompt))

            with ThreadPoolExecutor(WORKERS) as ex:
                llm = [None] * len(jobs) if no_llm else list(ex.map(lambda j: gem.json(j[4], PICK_SCHEMA, system=PICK_SYSTEM)[0], jobs))
            for (q, opts, sb, sr, _), out in zip(jobs, llm):
                actual = ans[q]
                for method, sc in (("B", sb), ("B+프로필(규칙)", sr)):
                    pick, top2 = ranked(opts, sc, nodes)
                    rows.append({"persona": p, "fold": k + 1, "qid": q, "method": method, "actual": actual,
                                 "pick": pick or "", "top1": pick == actual, "top2": actual in top2, "shaken": (p, q) in shaken_q})
                if out is None:
                    continue
                l1, l2 = f"{q}_{out['first']}", f"{q}_{out['second']}"
                rows.append({"persona": p, "fold": k + 1, "qid": q, "method": "B+프로필+LLM", "actual": actual, "pick": l1,
                             "top1": l1 == actual, "top2": actual in (l1, l2), "shaken": (p, q) in shaken_q})
            if gem:
                print(f"{p} fold {k + 1}: 프로필 시도 {attempts}회, 누적 Gemini 호출 {gem.usage['calls']}회 "
                      f"(캐시 {gem.usage['cached']}), 토큰 입력 {gem.usage['input']:,} 출력 {gem.usage['output']:,}", flush=True)

    res = pd.DataFrame(rows)
    tag = "_no_llm" if no_llm else ""
    res.to_csv(OUT / f"ablation{tag}.csv", index=False, encoding="utf-8-sig")
    md = ["# 프로필 비교 실험 (5-fold)", "",
          f"페르소나마다 300문항을 seed {SEED}로 섞어 60개씩 5묶음. 각 묶음은 나머지 240개 답으로 만든 프로필로 예측한다.",
          "무작위 기준 top-1 25%, top-2 50%. 괄호는 Wilson 95% CI. " + ("Gemini 없이 실행(--no-llm)." if no_llm else f"Gemini 모델 {gem.model}, temperature 0."), "",
          "| 페르소나 | 구분 | 방법 | n | top-1 | top-2 |", "|---|---|---|---|---|---|"]
    for p in PERSONAS:
        for scope, d0 in (("전체", res), ("흔들리지 않은 문항", res[~res.shaken]), ("흔들린 문항", res[res.shaken])):
            for m, d in d0[d0.persona == p].groupby("method", sort=False):
                k1, k2, n = int(d.top1.sum()), int(d.top2.sum()), len(d)
                c1, c2 = wilson(k1, n), wilson(k2, n)
                md.append(f"| {p} | {scope} | {m} | {n} | {k1 / n:.3f} ({c1[0]:.2f}–{c1[1]:.2f}) | {k2 / n:.3f} ({c2[0]:.2f}–{c2[1]:.2f}) |")
    if gem:
        cost = gem.usage["input"] * PRICE_IN + gem.usage["output"] * PRICE_OUT
        md += ["", f"Gemini 사용량(이번 실행, 캐시 제외): 호출 {gem.usage['calls']}회, 입력 {gem.usage['input']:,} 토큰, "
               f"출력 {gem.usage['output']:,} 토큰. 비용 추정 ${cost:.3f} (가정 가격 입력 $0.30/1M, 출력 $2.50/1M — 모델별 실제 가격은 확인 필요)."]
    (OUT / f"ablation{tag}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
