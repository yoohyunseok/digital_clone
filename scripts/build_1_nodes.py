"""2단계: 선택지를 노드 문서로 만든다.

입력: data/raw/Aing_최종_질문.csv (질문 파일만 사용, 페르소나 답변은 사용하지 않음)
출력: data/interim/option_nodes.csv
  node_id   : q{번호 3자리}_{A-D}  (질문 파일 행 순서 = 페르소나 파일 qid 순서, 1단계에서 확인)
  qid, option_letter, category, question, option_text
  doc       : "질문: {질문} / 선택지: {선택지}"
  same_option_text_group : 다른 질문과 선택지 문장이 완전히 같으면 그 문장, 아니면 빈 값
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/raw/Aing_최종_질문.csv"
OUT = ROOT / "data/interim/option_nodes.csv"

LETTERS = "ABCD"


def main():
    q = pd.read_csv(SRC, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    assert len(q) == 300, len(q)

    rows = []
    for i, r in q.iterrows():
        qid = f"q{i + 1:03d}"
        for k, letter in enumerate(LETTERS):
            opt = r[f"선택지{k + 1}"].strip()
            assert opt, (qid, letter)
            rows.append({
                "node_id": f"{qid}_{letter}",
                "qid": qid,
                "option_letter": letter,
                "category": r["카테고리"],
                "question": r["질문"].strip(),
                "option_text": opt,
                "doc": f"질문: {r['질문'].strip()} / 선택지: {opt}",
            })
    nodes = pd.DataFrame(rows)

    counts = nodes["option_text"].value_counts()
    dup = set(counts[counts > 1].index)
    nodes["same_option_text_group"] = nodes["option_text"].where(nodes["option_text"].isin(dup), "")

    assert len(nodes) == 1200 and nodes["node_id"].is_unique
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nodes.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"saved {len(nodes)} nodes -> {OUT}")
    print(f"same-option-text nodes: {(nodes['same_option_text_group'] != '').sum()}")


if __name__ == "__main__":
    main()
