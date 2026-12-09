"""5단계: Jev 판정 결과로 option_edges를 만든다.

입력: data/interim/candidate_pairs.csv, jev_full_raw.jsonl
출력: data/processed/option_edges.csv  (UTF-8 BOM)
  left, right, cosine, cosine_option, source,
  rel_p0..rel_p4, dir_SAME, dir_OPPOSITE, dir_MIXED, dir_UNCLEAR,
  p_relevant, support, opposite, mixed, opposite_a1, jev_model, prompt, input_tokens
  opposite_a1 = P(relevance>=2) × P(OPPOSITE)  — 시험용 보정 열. v1 문구가 반대 방향 쌍의 relevance를
    낮게 매기는 경향(OPPOSITE 쌍 평균 p_relevant 0.21 vs SAME 0.45)을 보정. 기본 opposite는 그대로 두고,
    어느 쪽을 쓸지는 정답 라벨로 확인한 뒤 정한다.
판정이 없는 후보 쌍이 있으면 멈춘다(4b를 다시 실행해 채운 뒤 실행).
같은 쌍이 두 번 기록돼 있으면(재실행 등) 마지막 기록을 쓴다.
"""
import json
from pathlib import Path

import pandas as pd

from jev_client import edge_weights

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data/interim"
OUT = ROOT / "data/processed/option_edges.csv"
DIRS = ["SAME", "OPPOSITE", "MIXED", "UNCLEAR"]


def main():
    cand = pd.read_csv(INTERIM / "candidate_pairs.csv", encoding="utf-8-sig")
    rows = {}
    for line in (INTERIM / "jev_full_raw.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        resp = rec["response"]
        rel = resp["answers"]["relevance"]["probabilities"]
        d = resp["answers"]["direction"]["probabilities"]
        rows[(rec["left"], rec["right"])] = {
            "left": rec["left"], "right": rec["right"],
            **{f"rel_p{k}": rel[str(k)] for k in range(5)},
            **{f"dir_{k}": d[k] for k in DIRS},
            **edge_weights(resp),
            "opposite_a1": (rel["2"] + rel["3"] + rel["4"]) * d["OPPOSITE"],
            "jev_model": resp["model"], "prompt": f"{rec['prompt']}+other_options" if rec["other_options"] else rec["prompt"],
            "input_tokens": resp["usage"]["input_tokens"],
        }
    jev = pd.DataFrame(rows.values())
    edges = cand[["left", "right", "cosine", "cosine_option", "source"]].merge(jev, on=["left", "right"], how="left")
    missing = edges["p_relevant"].isna().sum()
    if missing:
        raise SystemExit(f"판정 없는 후보 쌍 {missing:,}개 — build_4_jev_run.py를 다시 실행하세요")
    assert len(edges) == len(cand)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    edges.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"saved {len(edges):,} edges -> {OUT}")
    print("models:", edges.jev_model.value_counts().to_dict())
    cols = ["p_relevant", "support", "opposite", "mixed", "opposite_a1"]
    print(edges[cols].describe(percentiles=[.5, .9, .99]).round(3).to_string())
    for t in (0.3, 0.5, 0.7):
        print(f"  >={t}: " + "   ".join(f"{c} {(edges[c] >= t).sum():,}" for c in cols[1:]))
    print(f"  total input tokens {edges.input_tokens.sum():,} (${edges.input_tokens.sum() * 0.042 / 1e6:.2f})")


if __name__ == "__main__":
    main()
