"""사람 정답 라벨과 Jev 판정을 비교한다 (가이드: docs/labeling_guide.md). API 호출 없음.

입력: data/labels/label_sheet_<이름>.xlsx  (관련성 0-2, 방향 높아짐/낮아짐/판단 불가)
      data/labels/label_key.csv           (item_id ↔ 쌍, Jev 값)
      data/interim/option_nodes.csv       (문장 확인용)
출력: data/labels/agreement_report.md, data/labels/agreement_pairs.csv

비교 (전체 100쌍, 본 라벨 M21–M100 80쌍 각각):
  a. 관련성: 사람 0 대 1 이상 ↔ p_relevant(P(rel≥3)), P(rel≥2). 사람 2 대 나머지 ↔ p_relevant.
     ROC-AUC(부트스트랩 95% CI), 0.5 기준·최적 기준(카파 최대, 표본 안에서 고른 값이라 낙관적) 정확도·카파,
     사람 0/1/2 ↔ Jev 기대 관련성 스피어만.
  b. 방향: 사람 관련성 ≥1이고 방향이 있는 쌍. 높아짐→SAME, 낮아짐→OPPOSITE ↔ Jev SAME/OPPOSITE/MIXED 최댓값.
  c. 엣지 컬럼: opposite / opposite_a1 이 사람 '낮아짐'을, support 가 '높아짐'을 얼마나 잘 골라내는지.
  d. 가장 크게 어긋난 쌍.
사용: python check_label_agreement.py [라벨 시트 경로]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "data/labels"
SHEET = Path(sys.argv[1]) if len(sys.argv) > 1 else LAB / "label_sheet_유현석.xlsx"
DIRS = {"높아짐", "낮아짐", "판단 불가"}
N_BOOT, SEED = 1000, 42


def auc(score, y):
    """ROC-AUC = P(양성 점수 > 음성 점수), 동점은 0.5."""
    score, y = np.asarray(score, float), np.asarray(y, bool)
    pos, neg = score[y], score[~y]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg))


def auc_ci(score, y):
    rng = np.random.default_rng(SEED)
    score, y = np.asarray(score, float), np.asarray(y, bool)
    vals = [auc(score[i], y[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(N_BOOT))]
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return lo, hi


def kappa(a, b):
    a, b = pd.Series(list(a)), pd.Series(list(b))
    po = (a.values == b.values).mean()
    cats = set(a) | set(b)
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return np.nan if pe == 1 else (po - pe) / (1 - pe)


def binary_block(score, y, name):
    lo, hi = auc_ci(score, y)
    pred = score >= 0.5
    best = max(np.unique(score), key=lambda t: (kappa(score >= t, y), -abs(t - 0.5)))
    pb = score >= best
    return {"점수": name, "양성/전체": f"{int(y.sum())}/{len(y)}", "AUC": auc(score, y), "95% CI": f"{lo:.2f}–{hi:.2f}",
            "정확도@0.5": (pred == y).mean(), "카파@0.5": kappa(pred, y),
            "최적 기준": best, "정확도@최적": (pb == y).mean(), "카파@최적": kappa(pb, y)}


def load_labels():
    ws = load_workbook(SHEET, read_only=True)["라벨"]
    rows = list(ws.iter_rows(values_only=True))
    assert rows[0][7] == "관련성 (0-2)", f"0-2 시트가 아님: {rows[0][7]}"
    df = pd.DataFrame([(r[0], r[1], r[3], r[4], r[6], r[7], r[8], r[9]) for r in rows[1:]],
                      columns=["item_id", "lq", "lo", "rq", "ro", "human_rel", "human_dir", "memo"])
    df["human_dir"] = df.human_dir.str.strip()
    bad = df[df.human_rel.isna() | df.human_dir.isna() | ~df.human_rel.isin([0, 1, 2]) | ~df.human_dir.isin(DIRS)
             | ((df.human_rel == 0) & (df.human_dir != "판단 불가"))]
    assert bad.empty, f"형식 오류:\n{bad[['item_id', 'human_rel', 'human_dir']]}"
    df["human_rel"] = df.human_rel.astype(int)
    return df


def table(rows, fmt="{:.2f}"):
    df = pd.DataFrame(rows)
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join(fmt.format(v) if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def analyze(d, title):
    md = [f"## {title} (n={len(d)})", ""]
    related = (d.human_rel >= 1).values
    clear = (d.human_rel == 2).values
    md += ["### a. 관련성", "",
           table([binary_block(d.p_relevant.values, related, "p_relevant (rel≥3) → 사람 ≥1"),
                  binary_block(d.p_rel2.values, related, "P(rel≥2) → 사람 ≥1"),
                  binary_block(d.p_relevant.values, clear, "p_relevant (rel≥3) → 사람 2")]), "",
           f"스피어만(사람 0/1/2 ↔ Jev 기대 관련성 Σk·P(rel=k)): **{d.human_rel.corr(d.jev_exp_rel, method='spearman'):.2f}**", ""]

    dd = d[(d.human_rel >= 1) & (d.human_dir != "판단 불가")]
    h = dd.human_dir.map({"높아짐": "SAME", "낮아짐": "OPPOSITE"})
    conf = pd.crosstab(h.rename("사람"), dd.jev_dir.rename("Jev"))
    md += ["### b. 방향 (사람 관련성 ≥1, 방향 있음)", "",
           f"n={len(dd)}, 정확도 **{(h == dd.jev_dir).mean():.2f}**, 카파 **{kappa(h, dd.jev_dir):.2f}**", "",
           table(conf.reset_index().rename(columns={"사람": "사람 \\ Jev"}).to_dict("records"), "{}"), ""]

    down, up = (d.human_dir == "낮아짐").values, (d.human_dir == "높아짐").values
    rows = []
    for col, y, lab in [("opposite", down, "낮아짐"), ("opposite_a1", down, "낮아짐"), ("support", up, "높아짐")]:
        lo, hi = auc_ci(d[col].values, y)
        top = d.nlargest(20, col)
        rows.append({"컬럼": col, "대상": f"사람 {lab} ({int(y.sum())}쌍)", "AUC": auc(d[col].values, y), "95% CI": f"{lo:.2f}–{hi:.2f}",
                     "상위 20 중 대상": int((top.human_dir == lab).sum()),
                     "≥0.2 개수": int((d[col] >= 0.2).sum()), "≥0.2 중 대상": int(((d[col] >= 0.2) & y).sum())})
    md += ["### c. 엣지 컬럼", "", table(rows), ""]
    return md, rows


def main():
    lab = load_labels()
    key = pd.read_csv(LAB / "label_key.csv", encoding="utf-8-sig")
    nodes = pd.read_csv(ROOT / "data/interim/option_nodes.csv", encoding="utf-8-sig", keep_default_na=False)
    info = nodes.set_index("node_id")
    d = lab.merge(key, on="item_id", validate="one_to_one")
    assert len(d) == 100
    # 시트의 문장이 키의 노드와 같은지 확인 (시트·키가 서로 다른 표본이면 중단)
    assert (d.lo.values == info.option_text[d.left].values).all() and (d.ro.values == info.option_text[d.right].values).all()

    d["p_rel2"] = d.rel_p2 + d.rel_p3 + d.rel_p4
    d["jev_exp_rel"] = sum(k * d[f"rel_p{k}"] for k in range(5))
    d["jev_dir"] = d[["dir_SAME", "dir_OPPOSITE", "dir_MIXED"]].idxmax(axis=1).str.replace("dir_", "")

    md = ["# 정답 라벨 ↔ Jev 비교", "",
          '> **예비 라벨 (2026-12-10):** 라벨러 1명이 가이드 기준을 충분히 익히기 전에 매겼고, 라벨러 본인이 기준이 흔들렸다고 판단했다. 신뢰도가 낮으므로 아래 Jev 일치 수치는 참고용이다. 반대 엣지 선택은 데모 성능으로 다시 확인했다(`data/processed/demo/opposite_choice.md`).', "",
          f"라벨: `{SHEET.name}` (라벨러 1명). 사람 관련성 분포 {d.human_rel.value_counts().sort_index().to_dict()}, "
          f"방향 분포 {d.human_dir.value_counts().to_dict()}.",
          "파일럿 P01–P20은 가이드 2절 문장(넓은 성향이 아니라 가르는 기준을 본다)을 넣기 전에 매겼다. 그래서 본 라벨 80쌍만 따로도 본다.",
          "AUC 95% CI는 부트스트랩 1,000회. '최적 기준'은 같은 표본에서 카파가 가장 높은 값이라 낙관적이다.", ""]
    md_all, rows_all = analyze(d, "전체 100쌍")
    md_main, rows_main = analyze(d[~d.pilot], "본 라벨 M21–M100")
    md += md_all + md_main

    # d. 어긋난 쌍
    def short(nid):
        return f"{info.question[nid][:28]}… → **{info.option_text[nid]}**"

    d["mismatch"] = ""
    a = d[d.human_rel == 0].assign(gap=lambda x: x.p_relevant).nlargest(4, "gap").assign(mismatch="사람 0, Jev 관련 높음")
    b = d[d.human_rel == 2].assign(gap=lambda x: 1 - x.p_relevant).nlargest(3, "gap").assign(mismatch="사람 2, Jev 관련 낮음")
    flip = d[((d.human_dir == "높아짐") & (d.jev_dir == "OPPOSITE")) | ((d.human_dir == "낮아짐") & (d.jev_dir == "SAME"))]
    c = flip.assign(gap=lambda x: x[["dir_SAME", "dir_OPPOSITE"]].max(axis=1)).nlargest(3, "gap").assign(mismatch="방향 반대")
    worst = pd.concat([a, b, c])
    md += ["## d. 크게 어긋난 쌍", "",
           "| id | 유형 | 왼쪽 | 오른쪽 | 사람 | Jev p_relevant / SAME / OPP | 메모 |", "|---|---|---|---|---|---|---|"]
    for r in worst.itertuples():
        md.append(f"| {r.item_id} | {r.mismatch} | {short(r.left)} | {short(r.right)} | {r.human_rel}·{r.human_dir} | "
                  f"{r.p_relevant:.2f} / {r.dir_SAME:.2f} / {r.dir_OPPOSITE:.2f} | {r.memo if isinstance(r.memo, str) else ''} |")
    md.append("")
    md.append(f"방향이 반대로 갈린 쌍은 모두 {len(flip)}개: {', '.join(flip.item_id)}.")
    md.append("")

    (LAB / "agreement_report.md").write_text("\n".join(md), encoding="utf-8")
    cols = ["item_id", "pilot", "stratum", "left", "right", "human_rel", "human_dir", "memo", "p_relevant", "p_rel2",
            "jev_exp_rel", "jev_dir", "dir_SAME", "dir_OPPOSITE", "dir_MIXED", "support", "opposite", "opposite_a1", "cosine"]
    d[cols].to_csv(LAB / "agreement_pairs.csv", index=False, encoding="utf-8-sig")
    print("\n".join(md))


if __name__ == "__main__":
    main()
