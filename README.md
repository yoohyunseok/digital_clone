# 디지털 클론 — 공통 선택지 그래프

사용자가 네 개의 선택지 중 하나를 고르는 질문 300개에 답하면, 그 사람처럼 판단하는 "클론"을 만드는 팀 프로젝트다.
이 저장소에는 **Phase 2: 공통 선택지 그래프**와 그 그래프를 검증·시연하는 스크립트가 있다.

- 노드 1,200개 = 질문 300개 × 선택지 4개 (`q001_A` … `q300_D`)
- 엣지 58,242개 = 비슷한 선택지 쌍마다 Jev(TypeSafe)가 판정한 관계: `support`(함께 고를 만함), `opposite_a1`(반대)
- 그래프는 모든 사용자에게 공통이다. 사용자별로는 "어떤 노드를 골랐는가"만 표시한다.

## 진행 단계

| 단계 | 내용 | 상태 |
|---|---|---|
| Phase 1 | 질문 300개 작성 (`data/raw/Aing_최종_질문.csv`) | 완료 |
| Phase 2 | 공통 그래프: 노드 → 임베딩 → 후보쌍 → Jev 판정 → 엣지 | 완료 |
| 검증 1 | 페르소나 2명 투영 (`check_persona_projection.py`) | 완료 |
| 검증 2 | 정답 라벨 100쌍과 Jev 비교 (`check_label_agreement.py`) | 완료 |
| 데모 | 고른 답으로 다른 질문의 답을 예측 (`clone_demo.py`) | 최소 버전 |
| 다음 | 실제 사용자 데이터, 피드백 학습, 가치관 요약, 웹 UI | 미착수 |

## 파이프라인

`scripts/`에서 순서대로 실행한다. 파일별 입력·출력, 다시 돌릴 때는 [scripts/README.md](scripts/README.md)에 있다.

```
python build_1_nodes.py → build_2_embed.py → build_3_candidates.py → build_4_jev_run.py → build_5_edges.py
python check_persona_projection.py / check_label_sheet.py / check_label_agreement.py
python clone_demo.py
```

필요 패키지: pandas, numpy, httpx, python-dotenv, networkx, openpyxl (임베딩 단계는 torch, sentence-transformers).
Jev 키는 `.env`의 `TYPESAFE_API_KEY` (커밋하지 않음). Windows에서는 `PYTHONIOENCODING=utf-8`.

## 정답 라벨링 결과

라벨러 1명이 100쌍을 매겼다 (관련성 0 무관 / 1 약간 / 2 뚜렷 + 방향 높아짐/낮아짐/판단 불가, 가이드: [docs/labeling_guide.md](docs/labeling_guide.md)).
전체 결과: [data/labels/agreement_report.md](data/labels/agreement_report.md)

| 항목 | 전체 100쌍 | 본 라벨 80쌍 |
|---|---|---|
| 관련성 (사람 0 대 ≥1) ↔ Jev `p_relevant` AUC | 0.55 | 0.57 |
| 방향 일치 (사람이 방향을 준 쌍) | 0.72 (κ 0.41) | 0.74 (κ 0.46) |
| 사람 '낮아짐' 검출 AUC: `opposite_a1` / `opposite` | 0.74 / 0.65 | 0.72 / 0.59 |
| 사람 '높아짐' 검출 AUC: `support` | 0.71 | 0.73 |

- **결정: 반대 관계는 `opposite_a1`을 쓴다.** 낮아짐 쌍을 더 잘 골라내지만, 관계없는 쌍에도 값이 꽤 붙으므로 순위나 높은 기준값으로 쓴다.
- Jev의 **방향 판정은 쓸 만하지만, "관련이 있는가"는 사람 판단과 거의 맞지 않는다.** 엣지의 관련성 쪽은 노이즈가 크다고 본다.
- M77은 방향 입력 오타(낮아짐→높아짐)를 라벨러 확인 뒤 고쳤다.

## 클론 데모

한 사람이 고른 노드만 보고, 다른 질문의 네 선택지에 점수를 매긴다.

> 점수(선택지 o) = Σ (그 사람이 고른 노드 c) [ support(c, o) − opposite_a1(c, o) ]

가장 높은 선택지를 예측하고, 점수가 같거나 연결이 전혀 없으면 "근거 부족"으로 답하지 않는다. 점수에 크게 기여한 엣지를 근거로 보여 준다.
공식은 고정이며 페르소나 결과로 조정하지 않았다.

```
python scripts/clone_demo.py --persona 김도윤 --question q123      # 예측 + 근거
python scripts/clone_demo.py --persona 내답.csv --question q123      # 실제 사용자 (열: question_id, choice  예: q001,B)
python scripts/clone_demo.py --eval                                 # 두 페르소나 leave-one-out
```

**Leave-one-out 결과** (질문 하나를 가리고 나머지 299개 답으로 예측, 무작위 = 25%. 전체: [data/processed/demo/loo_summary.md](data/processed/demo/loo_summary.md))

| 페르소나 | 정확도 (95% CI) | 흔들리지 않은 문항 | 흔들린 문항 | 기준선: support만 |
|---|---|---|---|---|
| 김도윤 | 0.447 (0.39–0.50) | 0.465 | 0.071 (14문항) | 0.403 |
| 박서연 | 0.377 (0.32–0.43) | 0.389 | 0.133 (15문항) | 0.347 |

두 페르소나 모두 무작위보다 확실히 높다(p < 1e-6). 일부러 흔들린 답은 거의 맞히지 않는데, 성향대로 예측하므로 예상한 결과다. 300문항 모두 답했다(근거 부족 0건).

## 한계

- 라벨러 1명, 100쌍. 신뢰구간이 넓고, 표본 절반쯤은 Jev 값으로 층을 나눠 뽑았다.
- Jev는 결정적이지 않다. 같은 입력도 확률이 최대 0.1쯤 달라져 그래프를 똑같이 재현할 수 없다.
- 엣지의 관련성 판정이 사람 기준과 거의 맞지 않는다 (위 표).
- 페르소나는 일관되게 만든 가상 인물이라, 실제 사람보다 예측이 쉬울 수 있다.
- 데모 점수는 연결 수가 많은 선택지에 `opposite_a1`이 누적되어 불리해지는 경향이 있다(공식은 고정, 조정하지 않음).
- 새 자유 질문은 임베딩과 Jev 호출이 필요해 데모에서 지원하지 않는다. 300개 질문 안에서만 예측한다.

## 다음 단계

1. 실제 사용자 응답 수집 → "함께 고르는 비율"(lift)로 엣지와 데모를 다시 검증
2. 피드백 학습: 클론의 예측을 사용자가 고치면 반영
3. 고른 노드 군집으로 가치관 요약(문장은 LLM, 판단은 Jev)
4. 웹 UI
