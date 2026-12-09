"""정답 라벨링용 100쌍 시트를 만든다 (가이드: docs/labeling_guide.md).

표본 (seed 고정, option_edges에서 층별 추출, 가이드 기준 예시 쌍은 제외):
  same_text   같은 문장 쌍 (기준 예시에 쓴 2쌍 제외 → 3)
  a1_disputed opposite_a1 >= 0.3 이고 opposite < 0.2   (opposite / opposite_a1 선택에 직접 필요) 20
  opp_high    opposite >= 0.2                                                               15
  sup_high    support >= 0.5                                                                25
  mid         0.2 <= support < 0.5                                                          20
  low_rel     p_relevant < 0.15 이고 opposite_a1 < 0.3                                       17
파일럿 20쌍(P01–P20)은 층마다 고르게, 본 라벨 80쌍(M21–M100)은 섞어서 배치한다.

출력: data/labels/label_sheet_template.xlsx  라벨러용. Jev·코사인 값 없음
      data/labels/label_key.csv              비교용. item_id ↔ 쌍, 층, Jev·코사인 값 (라벨러에게 주지 않음)
"""
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/labels"
SEED = 42
ANCHORS = {("q045_B", "q199_A"), ("q180_B", "q295_B"), ("q213_A", "q288_C"), ("q200_D", "q216_A"),
           ("q040_C", "q261_C"), ("q062_A", "q224_B"), ("q114_D", "q120_A")}
STRATA = [  # (이름, 조건, 개수, 파일럿 개수)
    ("same_text", lambda e: e.same_option_text, 3, 1),
    ("a1_disputed", lambda e: (e.opposite_a1 >= 0.3) & (e.opposite < 0.2), 20, 4),
    ("opp_high", lambda e: e.opposite >= 0.2, 15, 3),
    ("sup_high", lambda e: e.support >= 0.5, 25, 5),
    ("mid", lambda e: (e.support >= 0.2) & (e.support < 0.5), 20, 4),
    ("low_rel", lambda e: (e.p_relevant < 0.15) & (e.opposite_a1 < 0.3), 17, 3),
]


def main():
    nodes = pd.read_csv(ROOT / "data/interim/option_nodes.csv", encoding="utf-8-sig", keep_default_na=False)
    edges = pd.read_csv(ROOT / "data/processed/option_edges.csv", encoding="utf-8-sig")
    cand = pd.read_csv(ROOT / "data/interim/candidate_pairs.csv", encoding="utf-8-sig")
    edges = edges.merge(cand[["left", "right", "same_option_text"]], on=["left", "right"])
    edges = edges[~edges.apply(lambda r: (r.left, r.right) in ANCHORS, axis=1)]

    picked, used = [], set()
    for name, cond, k, k_pilot in STRATA:
        pool = edges[cond(edges) & ~edges.set_index(["left", "right"]).index.isin(used)]
        s = pool.sample(k, random_state=SEED).assign(stratum=name)
        s["pilot"] = [True] * k_pilot + [False] * (k - k_pilot)
        used |= set(zip(s.left, s.right))
        picked.append(s)
    sample = pd.concat(picked)
    assert len(sample) == 100 and sample.pilot.sum() == 20

    pilot = sample[sample.pilot].sample(frac=1, random_state=SEED)
    main_ = sample[~sample.pilot].sample(frac=1, random_state=SEED)
    pilot["item_id"] = [f"P{i:02d}" for i in range(1, 21)]
    main_["item_id"] = [f"M{i:03d}" if i >= 100 else f"M{i:02d}" for i in range(21, 101)]
    sample = pd.concat([pilot, main_])

    OUT.mkdir(parents=True, exist_ok=True)
    key_cols = ["item_id", "pilot", "stratum", "left", "right", "cosine", "cosine_option", "source",
                "rel_p0", "rel_p1", "rel_p2", "rel_p3", "rel_p4", "dir_SAME", "dir_OPPOSITE", "dir_MIXED",
                "dir_UNCLEAR", "p_relevant", "support", "opposite", "opposite_a1", "mixed"]
    sample[key_cols].to_csv(OUT / "label_key.csv", index=False, encoding="utf-8-sig")

    info = nodes.set_index("node_id")
    by_q = nodes.groupby("qid")

    def others(nid):
        g = by_q.get_group(info.qid[nid])
        return "\n".join(f"· {t}" for i, t in zip(g.node_id, g.option_text) if i != nid)

    wb = Workbook()
    ws = wb.active
    ws.title = "라벨"
    header = ["item_id", "왼쪽 질문", "왼쪽 다른 선택지", "왼쪽 선택지", "오른쪽 질문", "오른쪽 다른 선택지",
              "오른쪽 선택지", "관련성 (0-2)", "방향", "메모"]
    ws.append(header)
    for r in sample.itertuples():
        ws.append([r.item_id, info.question[r.left], others(r.left), info.option_text[r.left],
                   info.question[r.right], others(r.right), info.option_text[r.right], None, None, None])

    widths = [8, 40, 28, 26, 40, 28, 26, 11, 11, 30]
    for col, w in zip("ABCDEFGHIJ", widths):
        ws.column_dimensions[col].width = w
    focal = PatternFill("solid", fgColor="FFF2CC")
    entry = PatternFill("solid", fgColor="DDEBF7")
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        row[3].fill = row[6].fill = focal
        row[3].font = row[6].font = Font(bold=True)
        for c in row[7:9]:
            c.fill = entry
    ws.freeze_panes = "B2"

    n = len(sample) + 1
    dv_rel = DataValidation(type="list", formula1='"0,1,2"', allow_blank=True,
                            error="0~2 중 하나를 고르세요", showErrorMessage=True)
    dv_dir = DataValidation(type="list", formula1='"높아짐,낮아짐,판단 불가"', allow_blank=True,
                            error="목록에서 고르세요", showErrorMessage=True)
    ws.add_data_validation(dv_rel)
    ws.add_data_validation(dv_dir)
    dv_rel.add(f"H2:H{n}")
    dv_dir.add(f"I2:I{n}")

    g = wb.create_sheet("가이드 요약")
    for line in [
        "핵심 질문: 어떤 사람이 '왼쪽 선택지'를 골랐다는 것만 안다면, '오른쪽 선택지'를 고를지 예측하는 데 도움이 되는가?",
        "관련성(0-2): 예측에 도움이 되는 정도. 높아지든 낮아지든 상관없이 적는다.",
        "  0 무관 (주제만 비슷한 경우 포함) / 1 약간 (기준이 일부 겹침) / 2 뚜렷 (같은 중심 기준으로 둘 다 결정됨)",
        "방향: 왼쪽을 고른 사람이 오른쪽을 고를 가능성이 높아짐 / 낮아짐 / 판단 불가 (관련성 0이면 판단 불가)",
        "규칙: 특정 인물을 떠올리지 않는다 · 질문과 다른 선택지를 함께 읽는다 · 문장이 같다고 높게 주지 않는다",
        "      반대쪽이어도 같은 기준이면 관련성은 높다 · 한 쌍에 30초~1분 · 서로 상의하지 않는다",
        "순서: P01–P20(파일럿)만 먼저 → 함께 이야기하며 가이드 수정 → M21–M100",
        "자세한 내용과 기준 예시: docs/labeling_guide.md",
    ]:
        g.append([line])
    g.column_dimensions["A"].width = 120
    wb.move_sheet("가이드 요약", offset=-1)
    wb.active = 1
    wb.save(OUT / "label_sheet_template.xlsx")

    print(sample.groupby("stratum").agg(n=("item_id", "size"), pilot=("pilot", "sum")).to_string())
    print(f"saved -> {OUT / 'label_sheet_template.xlsx'}, {OUT / 'label_key.csv'}")


if __name__ == "__main__":
    main()
