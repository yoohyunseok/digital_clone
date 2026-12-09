"""4단계-a: Jev 검증 배치.

50쌍 표본 (seed 고정): 같은 문장 5쌍 + source(doc/option/both)별 15쌍 × doc 코사인 3구간 균등.
조건 4개 × 50쌍 + 재현성 10쌍 × 2조건 재호출 = 220회.
  v0_noctx : 발표자료 문구 그대로, state에 다른 선택지 없음
  v1_noctx : 설명형 단계 문구, 다른 선택지 없음
  v1_ctx   : 설명형 단계 문구, state에 같은 질문의 다른 선택지(other_options) 포함
  v2_ctx   : relevance를 '같은 판단 축(같은 쪽/반대쪽 무관)'으로 바꾼 문구, other_options 포함
  재현성   : v1_noctx, v2_ctx 중 10쌍을 같은 payload로 한 번 더 호출 (rep=1)

출력: data/interim/jev_validation_sample.csv
      data/interim/jev_validation_raw.jsonl   (호출 1회당 1줄, 이어서 실행 가능)
      data/interim/jev_validation_summary.csv (쌍 × 조건별 확률·가중치)
"""
import json
from pathlib import Path

import pandas as pd

from jev_client import MODEL, PRICE_PER_INPUT_TOKEN, Jev, build_payload, edge_weights

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data/interim"
RAW = INTERIM / "jev_validation_raw.jsonl"
SEED = 42
CONDITIONS = {"v0_noctx": ("v0", False), "v1_noctx": ("v1", False), "v1_ctx": ("v1", True),
              "v2_ctx": ("v2", True)}
REPEAT_CONDS, N_REPEAT = {"v1_noctx", "v2_ctx"}, 10


def sample_pairs(cand):
    same = cand[cand.same_option_text]
    rest = cand[~cand.same_option_text].copy()
    parts = [same]
    for _, g in rest.groupby("source"):
        g = g.assign(bin=pd.qcut(g.cosine, 3, labels=["low", "mid", "high"]))
        parts += [b.sample(5, random_state=SEED) for _, b in g.groupby("bin", observed=True)]
    s = pd.concat(parts).drop(columns="bin", errors="ignore").reset_index(drop=True)
    assert len(s) == 50 and not s.duplicated(["left", "right"]).any()
    s["repeat"] = False
    s.loc[s.sample(N_REPEAT, random_state=SEED).index, "repeat"] = True
    return s


def main():
    nodes = pd.read_csv(INTERIM / "option_nodes.csv", encoding="utf-8-sig", keep_default_na=False)
    by_id = nodes.set_index("node_id").to_dict("index")
    others = nodes.groupby("qid")
    cand = pd.read_csv(INTERIM / "candidate_pairs.csv", encoding="utf-8-sig")

    sample_path = INTERIM / "jev_validation_sample.csv"
    if sample_path.exists():
        sample = pd.read_csv(sample_path, encoding="utf-8-sig")
    else:
        sample = sample_pairs(cand)
        sample.to_csv(sample_path, index=False, encoding="utf-8-sig")

    def other_opts(nid):
        q = by_id[nid]["qid"]
        return [t for i, t in zip(others.get_group(q).node_id, others.get_group(q).option_text) if i != nid]

    jobs = []
    for r in sample.itertuples():
        for cond, (prompt, ctx) in CONDITIONS.items():
            reps = [0, 1] if (r.repeat and cond in REPEAT_CONDS) else [0]
            for rep in reps:
                jobs.append((f"{cond}|{r.left}|{r.right}|{rep}", cond, r.left, r.right, rep, prompt, ctx))

    done = set()
    if RAW.exists():
        done = {json.loads(l)["key"] for l in RAW.read_text(encoding="utf-8").splitlines() if l.strip()}
    jev = Jev()
    print(f"mode: {'STUB (키 없음)' if jev.stub else MODEL}; jobs {len(jobs)}, already done {len(done)}")

    with RAW.open("a", encoding="utf-8") as f:
        for key, cond, l, r_, rep, prompt, ctx in jobs:
            if key in done:
                continue
            payload = build_payload(by_id[l], by_id[r_], prompt,
                                    other_opts(l) if ctx else None, other_opts(r_) if ctx else None)
            resp = jev.call(payload)
            f.write(json.dumps({"key": key, "cond": cond, "left": l, "right": r_, "rep": rep,
                                "request": payload, "response": resp}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {key}  model={resp['model']}", flush=True)

    # ---- 요약 ----
    rows = []
    for line in RAW.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        resp = rec["response"]
        rel = resp["answers"]["relevance"]["probabilities"]
        d = resp["answers"]["direction"]["probabilities"]
        rows.append({
            "cond": rec["cond"], "left": rec["left"], "right": rec["right"], "rep": rec["rep"],
            "model": resp["model"],
            **{f"rel_{k}": rel.get(k) for k in "01234"},
            **{f"dir_{k}": d.get(k) for k in ["SAME", "OPPOSITE", "MIXED", "UNCLEAR"]},
            **edge_weights(resp),
            "input_tokens": resp["usage"]["input_tokens"],
        })
    summ = pd.DataFrame(rows).merge(
        sample[["left", "right", "source", "cosine", "cosine_option", "same_option_text", "repeat"]],
        on=["left", "right"])
    summ.to_csv(INTERIM / "jev_validation_summary.csv", index=False, encoding="utf-8-sig")

    print("\n== 토큰 / 비용 ==")
    tok = summ[summ.rep == 0].groupby("cond").input_tokens.mean()
    n_cand = len(cand)
    for c, t in tok.items():
        print(f"  {c}: 평균 입력 {t:.0f} 토큰/호출 → 전체 {n_cand:,}쌍 ≈ {t * n_cand / 1e6:.1f}M 토큰 ≈ ${t * n_cand * PRICE_PER_INPUT_TOKEN:.2f}")


if __name__ == "__main__":
    main()
