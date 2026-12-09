"""프로필이 예측에 도움이 되는지 5-fold로 비교한다 (페르소나마다, seed 42로 300문항을 60개씩 5묶음).

각 fold: 나머지 240개 답만으로 profile.json + PROFILE.md(LLM)를 만들고, 가린 60개를 예측한다.
  B          clone_chat_demo의 B: 검색 20 + 1홉 후보(최대 50)로 Σ[support − opposite_a1]
  B+프로필    B 점수 + Σ support(e, o), e = 프로필 성향 군집의 근거 노드(군집마다 상위 6개). 미리 정한 고정 공식.
  B+프로필+LLM LLM이 PROFILE.md + 질문마다 근거 10개(B 후보 중 네 선택지와의 |support − opposite_a1| 최댓값이 큰 순)
             + 질문·선택지를 보고 1·2순위를 고른다. 그래프 점수는 주지 않는다.
             한 번에 --batch개 질문을 묻는다(프로필은 한 번만 넣음). 빠지거나 형식이 틀린 답은 그 질문만 다시 묻는다.
공식·기준값은 결과를 보고 바꾸지 않았다. 흔들린답은 결과를 나눠 보는 데만 쓴다.
옵션: --no-llm (B와 규칙만), --llm gemini|local|groq (기본 LLM_BACKEND), --folds N (앞 N개 fold만), --batch N
      --per-fold K: fold마다 섞인 순서의 앞 K문항만 평가 (무료 토큰 한도용, 미리 정한 부분집합; B·규칙도 같은 문항으로 비교)
      --dry-run: 호출 없이 예상 호출 수·토큰·시간만 출력.  --max-calls N: 실제 호출이 N회를 넘으면 멈춤 (응답은 캐시에 남음)
Groq처럼 요청 크기 상한이 작은 백엔드(compact)는 근거를 8개, 질문 문장을 짧게 넣는다.
출력: data/processed/profile/ablation[_no_llm|_<백엔드>].{csv,md}, folds/<페르소나>/fold<k>/
"""
import argparse
import json
import re
import sys

import numpy as np
import pandas as pd

from build_profile import OUT, build_profile, load
from clone_chat_demo import load_emb, ranked, run
from clone_demo import PERSONAS, RAW, load_answers, load_graph, wilson
from llm_client import TOKENS_PER_CHAR, get_llm
from write_profile_md import write_profile

N_FOLDS, SEED, N_LLM_EVIDENCE = 5, 42, 10
LETTERS = "ABCD"
PICK_SYSTEM = ("너는 한 사람의 클론이다. 아래 프로필과 그 사람이 실제로 고른 답만 근거로, 새 질문에서 그 사람이 고를 선택지를 예측한다. "
               "일반적인 정답이나 너의 선호가 아니라 이 사람의 기록이 가리키는 쪽을 고른다. "
               "질문마다 first는 가장 가능성 높은 선택, second는 그다음(first와 달라야 함).")


def pick_schema(qids):
    return {"type": "object", "properties": {"answers": {"type": "array", "items": {
        "type": "object", "properties": {"qid": {"type": "string", "enum": list(qids)},
                                         "first": {"type": "string", "enum": list(LETTERS)},
                                         "second": {"type": "string", "enum": list(LETTERS)}},
        "required": ["qid", "first", "second"]}}}, "required": ["answers"]}


def make_item(q, opts, cand, nodes, W, compact):
    n_ev, qlen = (8, 40) if compact else (N_LLM_EVIDENCE, 80)
    top = cand[np.argsort(-np.abs(W[np.ix_(opts, cand)]).max(axis=0))[:n_ev]]
    return {"qid": q, "question": nodes.question[opts[0]], "options": [nodes.option_text[o] for o in opts], "qlen": qlen,
            "evidence": [{"qid": nodes.qid[c], "question": nodes.question[c], "chosen": nodes.option_text[c]} for c in top]}


def batch_prompt(profile_md, items):
    lines = [profile_md, "", f"아래 {len(items)}개 질문 각각에 대해 이 사람이 고를 선택지를 예측하라. 질문마다 그 질문의 근거 답을 참고한다."]
    for it in items:
        lines += ["", f"## {it['qid']}", it["question"]] + [f"{l}. {t}" for l, t in zip(LETTERS, it["options"])]
        lines.append("근거 답:")
        lines += [f"- {e['qid']}: {e['question'][:it.get('qlen', 80)]} → 고른 선택: {e['chosen']}" for e in it["evidence"]]
    return "\n".join(lines)


def llm_picks(llm, profile_md, items, batch):
    """{qid: (first, second)}. 묶음으로 묻고, 빠지거나 틀린 질문은 하나씩 다시 묻는다."""
    got = {}
    for i in range(0, len(items), batch):
        part = items[i:i + batch]
        if hasattr(llm, "max_out"):
            llm.max_out = 40 * len(part) + 150
        out, _ = llm.json(batch_prompt(profile_md, part), pick_schema([it["qid"] for it in part]), system=PICK_SYSTEM)
        for a in out.get("answers", []):
            if isinstance(a, dict) and a.get("qid") in {it["qid"] for it in part} and a.get("first") in LETTERS and a.get("second") in LETTERS:
                got.setdefault(a["qid"], (a["first"], a["second"]))
    for it in items:
        if it["qid"] not in got:
            if hasattr(llm, "max_out"):
                llm.max_out = 200
            out, _ = llm.json(batch_prompt(profile_md, [it]), pick_schema([it["qid"]]), system=PICK_SYSTEM)
            a = (out.get("answers") or [{}])[0]
            got[it["qid"]] = (a.get("first", ""), a.get("second", ""))
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--llm", help="gemini | local (기본: .env의 LLM_BACKEND)")
    ap.add_argument("--folds", type=int, default=N_FOLDS)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--per-fold", type=int, default=60)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-calls", type=int)
    ap.add_argument("--compact", action="store_true", help="dry-run에서 compact 크기로 계산")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    g, emb = load_graph(), load_emb()
    nodes, idx, W, S, A, has = g
    _, edges = load()
    shaken = pd.read_csv(RAW / "Aing_답변_채점용_흔들린답.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    shaken_q = set(zip(shaken["페르소나"], shaken.qid))
    llm = None if (args.no_llm or args.dry_run) else get_llm(args.llm)
    if llm and args.max_calls is not None:
        llm.max_calls = args.max_calls
    compact = getattr(llm, "compact", False) or args.compact
    plan = {"calls": 0, "tokens": 0}
    rows = []
    for p in PERSONAS:
        ans = load_answers(p, nodes)
        qids = np.random.default_rng(SEED).permutation(sorted(ans))
        for k in range(args.folds):
            fold_order = list(qids[k * 60:(k + 1) * 60])
            fold = set(fold_order)
            evalq = fold_order[:args.per_fold]
            train = {q: n for q, n in ans.items() if q not in fold}
            prof = build_profile(ans, nodes, edges, exclude=fold)
            d = OUT / "folds" / p / f"fold{k + 1}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "profile.json").write_text(json.dumps(prof, ensure_ascii=False, indent=1), encoding="utf-8")
            md, attempts = "", 0
            if args.dry_run:
                from write_profile_md import SCHEMA, SYSTEM, render_input
                plan["calls"] += 1
                plan["tokens"] += int((len(render_input(prof, compact)) + len(SYSTEM) + 600) * TOKENS_PER_CHAR) + 2500
            if llm:
                _, md, attempts = write_profile(prof, llm)
                (d / f"PROFILE_{re.sub(r'[^A-Za-z0-9.-]', '_', llm.model)}.md").write_text(md, encoding="utf-8")
            ev_nodes = np.array([idx[e["node_id"]] for t in prof["tendencies"] for e in t["evidence"]])

            items, scores = [], {}
            for q in sorted(evalq):
                opts, _, sb, cand, _ = run(q, train, g, emb)
                scores[q] = (opts, sb, sb + S[np.ix_(opts, ev_nodes)].sum(axis=1))
                items.append(make_item(q, opts, cand, nodes, W, compact))
            if args.dry_run:
                for i in range(0, len(items), args.batch):
                    part = items[i:i + args.batch]
                    plan["calls"] += 1
                    plan["tokens"] += int((2200 + len(PICK_SYSTEM) + 400 + len(batch_prompt("", part))) * TOKENS_PER_CHAR) + 40 * len(part) + 150
                continue
            picks = llm_picks(llm, md, items, args.batch) if llm else {}
            for q, (opts, sb, sr) in scores.items():
                actual, sh = ans[q], (p, q) in shaken_q
                for method, sc in (("B", sb), ("B+프로필(규칙)", sr)):
                    pick, top2 = ranked(opts, sc, nodes)
                    rows.append({"persona": p, "fold": k + 1, "qid": q, "method": method, "actual": actual,
                                 "pick": pick or "", "top1": pick == actual, "top2": actual in top2, "shaken": sh})
                if q in picks:
                    l1, l2 = (f"{q}_{x}" for x in picks[q])
                    rows.append({"persona": p, "fold": k + 1, "qid": q, "method": "B+프로필+LLM", "actual": actual, "pick": l1,
                                 "top1": l1 == actual, "top2": actual in (l1, l2), "shaken": sh})
            if llm:
                print(f"{p} fold {k + 1}: 프로필 시도 {attempts}회, 누적 호출 {llm.usage['calls']}회 (캐시 {llm.usage['cached']}), "
                      f"토큰 입력 {llm.usage['input']:,} 출력 {llm.usage['output']:,}", flush=True)

    if args.dry_run:
        print(f"예상: 호출 {plan['calls']}회, 토큰 약 {plan['tokens']:,} (글자×{TOKENS_PER_CHAR} + 출력 상한, 보수적), "
              f"분당 8,000 토큰 기준 약 {plan['tokens'] / 8000:.0f}분. 평가 문항 {len(PERSONAS)}명 × {args.folds} fold × {args.per_fold}개.")
        return
    res = pd.DataFrame(rows)
    tag = ("_no_llm" if not llm else f"_{args.llm or 'llm'}") + (f"_k{args.per_fold}" if args.per_fold < 60 else "")
    res.to_csv(OUT / f"ablation{tag}.csv", index=False, encoding="utf-8-sig")
    md = ["# 프로필 비교 실험", "",
          f"페르소나마다 300문항을 seed {SEED}로 섞어 60개씩 5묶음 중 앞 {args.folds}개. 각 묶음은 나머지 240개 답으로 만든 프로필로 예측한다.",
          f"평가 문항: 묶음마다 섞인 순서의 앞 {args.per_fold}개 (모든 방법이 같은 문항).",
          "무작위 기준 top-1 25%, top-2 50%. 괄호는 Wilson 95% CI. " + (f"LLM {llm.model}, temperature 0, {args.batch}문항씩." if llm else "LLM 없이 실행(--no-llm)."), "",
          "| 페르소나 | 구분 | 방법 | n | top-1 | top-2 |", "|---|---|---|---|---|---|"]
    for p in PERSONAS:
        for scope, d0 in (("전체", res), ("흔들리지 않은 문항", res[~res.shaken]), ("흔들린 문항", res[res.shaken])):
            for m, d in d0[d0.persona == p].groupby("method", sort=False):
                k1, k2, n = int(d.top1.sum()), int(d.top2.sum()), len(d)
                c1, c2 = wilson(k1, n), wilson(k2, n)
                md.append(f"| {p} | {scope} | {m} | {n} | {k1 / n:.3f} ({c1[0]:.2f}–{c1[1]:.2f}) | {k2 / n:.3f} ({c2[0]:.2f}–{c2[1]:.2f}) |")
    if llm:
        md += ["", f"LLM 사용량(이번 실행, 캐시 제외): 호출 {llm.usage['calls']}회, 입력 {llm.usage['input']:,} 토큰, "
               f"출력 {llm.usage['output']:,} 토큰, 비용 추정 ${llm.cost():.3f} (로컬은 0)."]
    (OUT / f"ablation{tag}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
