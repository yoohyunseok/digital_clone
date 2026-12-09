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
| 프로필 | 그래프 → profile.json → Gemini PROFILE.md (인용 검사), Jev 검증은 구현만 | 생성 완료, Gemini 비교는 한도 대기 |
| 데모 2 | 레퍼런스형 근거 선택(검색 + 1홉), LLM·Jev 없음 (`clone_chat_demo.py`) | A/B 비교 완료, C(Jev 재순위)는 대기 |
| 다음 | 실제 사용자 데이터, 피드백 학습, 가치관 요약, 웹 UI | 미착수 |

## 파이프라인

`scripts/`에서 순서대로 실행한다. 파일별 입력·출력, 다시 돌릴 때는 [scripts/README.md](scripts/README.md)에 있다.

```
python build_1_nodes.py → build_2_embed.py → build_3_candidates.py → build_4_jev_run.py → build_5_edges.py
python check_persona_projection.py / check_label_sheet.py / check_label_agreement.py
python clone_demo.py / clone_chat_demo.py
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

## 프로필 생성

레퍼런스 설계처럼 **판단은 그래프, 문장은 LLM**으로 나눴다.

1. `build_profile.py` (API 없음): 고른 노드를 그래프에 투영해 `profile.json`을 만든다.
   - 성향: support ≥ 0.5로 연결된 Louvain 군집(크기 ≥ 3)
   - 조건 후보: opposite_a1 상위 5% 쌍
   - 미확인: 연결이 없는 선택
   - 모든 항목에 질문 번호가 붙는다.
2. `write_profile_md.py` (Gemini): `profile.json`에 든 질문·선택만 보고 주장 목록(JSON)을 쓴다. 각 주장은 `kind`, `text`, `evidence_ids`, `counter_ids`를 갖는다.
   - 다음 조건 중 하나라도 어기면 다시 쓰게 한다(최대 2번): 근거 번호가 없음, 프로필에 없는 번호를 인용함, 본문에 번호를 씀, 성격 유형·심리 상태 표현을 씀.
   - 통과한 주장을 요약 / 판단 원칙 / 조건 / 미확인 순서로 `PROFILE.md`에 쓴다.
3. `verify_profile_claims.py` (Jev): 레퍼런스의 주장 검증(supported ≥ 0.75, overgeneralized ≤ 0.25)을 구현했다. **유료라 실행하지 않았다.** 두 페르소나 46개 주장 기준 예상 비용은 약 $0.002다. Jev 관련성이 사람 판단과 거의 맞지 않았으므로(AUC 0.55) 실행하더라도 참고용이다.

결과물: [김도윤](data/processed/profile/김도윤/PROFILE.md), [박서연](data/processed/profile/박서연/PROFILE.md)

**프로필이 예측을 돕는가** (5-fold: 240개 답으로 프로필을 만들고 가린 60개를 예측, top-1 / top-2, [전체](data/processed/profile/ablation_no_llm.md))

| 페르소나 | B (검색 + 그래프) | B + 프로필(규칙) | B + 프로필 + Gemini |
|---|---|---|---|
| 김도윤 | 0.42 / 0.69 | 0.43 / 0.70 | 미실행 |
| 박서연 | 0.39 / 0.64 | 0.37 / 0.64 | 미실행 |

- 규칙 방식(성향 군집 근거 노드와의 support를 더함)은 차이가 없다. 같은 그래프 정보를 한 번 더 더하는 셈이라 예상된 결과다.
- Gemini 방식은 `eval_profile.py`에 구현되어 있지만, Gemini **무료 등급 한도(모델당 하루 20회)**에 걸려 멈췄다. 약 610회 호출이 필요하고, 결제를 켠 키로 `python eval_profile.py`를 실행하면 된다.
- 최종 답변: `clone_chat_demo.py --answer`는 Gemini가 PROFILE.md와 근거 10개로 짧은 답을 쓴다(predicted_choice, confidence, evidence, counterevidence, follow_up). 선택은 그래프 점수로 하고, `--llm-pick`을 주면 Gemini가 고른다. 인용은 주어진 근거 번호만 허용한다.

## 레퍼런스 설계와 비교

비교 대상: 이지홍 레퍼런스 설계(2026-10 발표 자료). 레퍼런스는 다섯 영역으로 나뉜다. 공통 전처리, 답변 수집(웹), 프로필(그래프 투영 → LLM이 profile 작성 → Jev 검증), 클론 채팅(검색 → Jev 재순위 → LLM 답변), 블라인드 평가.
**LLM은 프로필 문장과 최종 답변 작성에만 쓰고, 근거 판단은 Jev가 한다.** 우리 원칙("판단은 Jev, 문장은 LLM")과 같다.

**같은 점**
- 노드 1,200개, 코사인 후보쌍, Jev 관련성 0–4 + 방향, `support/opposite = p_relevant × P(방향)`
- 고른 노드만 쓰는 그래프 투영, 군집·긴장 관계 (`check_persona_projection.py`)

**다른 점**
- 후보쌍: 레퍼런스는 doc 코사인 상위 50개, 우리는 doc 상위 50개와 선택지 문장 상위 25개의 합집합(58,242쌍).
- Jev 입력: 우리는 같은 질문의 다른 선택지 3개를 함께 넣는다(`other_options`).
- 재현성: 레퍼런스는 "버전을 고정하면 같은 그래프"라고 가정한다. 우리가 측정해 보니 같은 입력에도 확률이 최대 0.1쯤 달라진다.
- 검증: 우리는 정답 라벨 100쌍으로 확인했다. 관련성은 사람 판단과 거의 맞지 않고(AUC 0.55), 방향은 72% 일치했다. **레퍼런스처럼 관련성 값에 기준을 걸어 거르는 단계는 효과를 따로 확인해야 한다.**
- 반대 관계: 우리는 라벨 결과로 `opposite` 대신 `opposite_a1`을 쓴다.

**우리에게 아직 없는 것**
- 프로필: 생성은 했고(위 절), Jev 주장 검증은 구현만 하고 실행하지 않았다
- 채팅: 질문 정규화, Jev 재순위(유용성 0–4, 역할 5종). LLM 최종 답변은 `--answer`로 추가했다
- 질문 응답 웹, 별도 블라인드 평가 질문 세트, 인프라(Next.js/Vercel, Lambda, Supabase pgvector, R2)

**레퍼런스형 근거 선택을 LLM·Jev 없이 재현한 비교** (`scripts/clone_chat_demo.py`, 전체: [data/processed/demo/chat_ablation.md](data/processed/demo/chat_ablation.md))
- A = 임베딩 검색만: 고른 답 중 가까운 20개와 선택지 문장이 얼마나 비슷한지
- B = A + 그래프: 검색 20개와 1홉 확장 후보(최대 50개)에 대해 Σ[support − opposite_a1]
- C = B + Jev 재순위: 유료 호출이라 비용 승인 전까지 돌리지 않았다.
- leave-one-out, top-1(무작위 25%) / top-2(무작위 50%), 300문항 전체:

| 페르소나 | A 임베딩만 | B A+그래프 | 전체 그래프 (clone_demo) |
|---|---|---|---|
| 김도윤 | 0.29 / 0.53 | 0.44 / 0.70 | 0.45 / 0.69 |
| 박서연 | 0.30 / 0.56 | 0.39 / 0.62 | 0.38 / 0.63 |

- 임베딩만으로는 무작위와 비슷하다. 이 문제에서 문장이 비슷한지는 선택을 거의 설명하지 못한다.
- 그래프를 더하면 top-1이 9–15%p 오른다. 근거를 50개 이내로 줄여도 전체 299개를 쓸 때와 거의 같다.
- 그래서 레퍼런스처럼 근거를 8–12개로 좁히고 LLM이 답하게 하더라도, 근거를 고르는 데는 그래프가 핵심이다. Jev 재순위(C)가 B보다 나은지는 비용 승인 뒤에 확인한다.

## 한계

- 라벨러 1명, 100쌍. 신뢰구간이 넓고, 표본 절반쯤은 Jev 값으로 층을 나눠 뽑았다.
- Jev는 결정적이지 않다. 같은 입력도 확률이 최대 0.1쯤 달라져 그래프를 똑같이 재현할 수 없다.
- 엣지의 관련성 판정이 사람 기준과 거의 맞지 않는다 (위 표).
- 페르소나는 일관되게 만든 가상 인물이라, 실제 사람보다 예측이 쉬울 수 있다.
- 데모 점수는 연결 수가 많은 선택지에 `opposite_a1`이 누적되어 불리해지는 경향이 있다(공식은 고정, 조정하지 않음).
- Gemini 무료 등급은 모델당 하루 20회라 평가를 다 돌리지 못했다. `.env`의 `GEMINI_MODEL=gemini-2.5-flash`는 새 사용자에게 막혀 있어 `gemini-3.5-flash`로 돌렸다.
- 새 자유 질문은 `clone_chat_demo.py --ask`가 가장 가까운 기존 질문으로 대신 답할 뿐이다. 진짜 질문 정규화와 새 질문의 Jev 판정은 없다.

## 다음 단계

1. 실제 사용자 응답 수집 → "함께 고르는 비율"(lift)로 엣지와 데모를 다시 검증
2. 피드백 학습: 클론의 예측을 사용자가 고치면 반영
3. 고른 노드 군집으로 가치관 요약(문장은 LLM, 판단은 Jev)
4. 웹 UI
