# scripts

`scripts/` 폴더 안에서 실행한다. 각 스크립트는 앞 단계가 남긴 파일을 읽으므로, 실패한 단계부터 다시 돌리면 된다.

- `build_*`: 공통 그래프를 만드는 순서대로 번호가 붙어 있다.
- `check_*`: 그래프를 검증·분석한다. 그래프 생성에는 영향을 주지 않는다.
- `clone_demo.py`: 고른 답으로 다른 질문의 답을 예측하는 최소 데모와 leave-one-out 평가. 그래프를 바꾸지 않는다.

| 파일 | 예전 이름 | 하는 일 | 입력 → 출력 | 다시 돌릴 때 |
|---|---|---|---|---|
| `jev_client.py` | (같음) | Jev API 호출 공통 모듈. 프롬프트(v0/v1/v2), 재시도, 키가 없을 때 stub | — | 직접 실행하지 않음 |
| `build_1_nodes.py` | `s2_build_option_nodes.py` | 선택지 노드 1,200개와 노드 문서("질문: … / 선택지: …") 생성 | `data/raw/Aing_최종_질문.csv` → `data/interim/option_nodes.csv` | 질문지가 바뀌었을 때 |
| `build_2_embed.py` | `s3a_embed.py` | bge-m3로 노드 문서와 선택지 문장을 각각 임베딩 | `option_nodes.csv` → `embeddings.npy`, `embeddings_option.npy`, `embeddings_meta.json` | 노드가 바뀌었거나 임베딩 모델을 바꿀 때 (CPU 몇 분) |
| `build_3_candidates.py` | `s3b_candidates.py` | 노드마다 비슷한 후보를 뽑아 합치고 중복 제거 (문서 기준 top-50 + 선택지 기준 top-25) | 임베딩 → `candidate_pairs.csv`, `candidates_diagnostics.json` | 임베딩이나 K 값이 바뀌었을 때 |
| `build_4_jev_run.py` | `s4b_full_run.py` | 후보 쌍 전체를 Jev로 판정 (v1 문구 + 다른 선택지). 끊겨도 이어서 실행됨 | `candidate_pairs.csv` → `jev_full_raw.jsonl`, `jev_full_failures.jsonl`, `jev_full_meta.json` | 후보가 바뀌었거나 실패한 쌍이 있을 때. **API 비용 발생** (전체 약 $2.6) |
| `build_5_edges.py` | `s5_build_edges.py` | Jev 판정으로 엣지 가중치(support / opposite / mixed / opposite_a1) 계산 | `candidate_pairs.csv`, `jev_full_raw.jsonl` → `data/processed/option_edges.csv` | 4단계 뒤, 또는 가중치 계산식을 바꿀 때 (API 호출 없음) |
| `check_jev_prompts.py` | `s4a_validation.py` | Jev 프롬프트 검증 배치: 50쌍 × 문구 조건 4개 + 재현성 재호출. 이미 끝난 실험 | `candidate_pairs.csv` → `jev_validation_*.csv/jsonl` | 새 문구를 시험할 때. **API 비용 발생** (1센트 미만) |
| `check_persona_projection.py` | `s6_projection.py` | 페르소나 선택을 그래프에 투영해 support 군집, 긴장 관계, 흔들린 문항 비교 | `option_edges.csv`, 페르소나 답변, 흔들린답 → `data/processed/projection/` | 엣지가 바뀌었을 때 |
| `check_label_sheet.py` | `s7_label_sheet.py` | 정답 라벨링용 100쌍 시트와 비교용 키 생성 (가이드: `docs/labeling_guide.md`) | `option_edges.csv` → `data/labels/label_sheet_template.xlsx`, `label_key.csv` | 표본을 다시 뽑을 때. **라벨을 매기기 시작한 뒤에는 다시 돌리지 말 것** |
| `feedback.py` | (새 파일) | 피드백 기록(`--feedback correct|wrong --actual`) → 답 집합 반영 → 고정 규칙으로 바뀐 주장만 근거/반례 갱신, 원칙→조건 강등, 바뀐 주장만 LLM이 문장 수정, 변경 기록. `--predict`는 피드백 반영 예측 | 페르소나/CSV 답, `profile/<이름>/profile_claims.json` → `data/processed/feedback/<이름>/{feedback.jsonl, changelog.jsonl, profile.json, profile_claims.json, PROFILE.md}` | 피드백을 줄 때마다 |
| `eval_feedback.py` | (새 파일) | 피드백 시뮬레이션(그래프만): 아는 답 100 / 시험 100 / 풀 100, seed 5개, 대조군·틀린 것만 변형 | 페르소나 답 → `data/processed/feedback/eval_feedback.{csv,md}` | 공식이 바뀔 때 |
| `check_opposite_choice.py` | (새 파일) | 반대 엣지 선택 재확인: 전체 그래프 leave-one-out으로 support−opposite / support−opposite_a1 / support만 비교, 짝지은 McNemar. API 없음, 흔들린답 안 씀 | `option_edges.csv`, 페르소나 답 → `data/processed/demo/opposite_choice.{csv,md}` | 엣지나 공식이 바뀔 때 |
| `check_label_agreement.py` | (새 파일) | 사람 정답 라벨과 Jev 판정 비교: 관련성 AUC·카파, 방향 일치, `opposite`/`opposite_a1`/`support` 비교, 크게 어긋난 쌍 | `label_sheet_<이름>.xlsx`, `label_key.csv` → `data/labels/agreement_report.md`, `agreement_pairs.csv` | 라벨이 모두 끝난 뒤. 라벨러가 늘면 시트 경로를 인자로 준다 |
| `clone_demo.py` | (새 파일) | 데모: 선택지 점수 = Σ[support − opposite_a1] (고른 노드 기준), 근거 엣지 표시, 근거 부족이면 답하지 않음. `--eval`은 두 페르소나 leave-one-out | `option_edges.csv`, 페르소나 답(또는 `question_id,choice` CSV) → `data/processed/demo/loo_results.csv`, `loo_summary.json`, `loo_summary.md` | 엣지나 공식이 바뀔 때. 흔들린답은 결과를 나눠 보는 데만 쓴다 |
| `clone_chat_demo.py` | (새 파일) | 레퍼런스형 근거 선택 재현(LLM·Jev 없음): bge-m3 검색 상위 20 + 1홉 확장(엣지 ≥0.2, 최대 50) → Σ[support − opposite_a1], 확신 구간, 근거·반대 근거. `--ask`는 가장 가까운 기존 질문으로 대신 답한다. `--eval`은 A 임베딩만 / B +그래프 / 전체 그래프 비교. `--rerank`(Jev, 유료)는 비용 승인 전이라 막혀 있다 | `embeddings*.npy`, `option_edges.csv`, 페르소나 답 → `data/processed/demo/chat_ablation.csv`, `chat_ablation.md` | 엣지나 기준이 바뀔 때 |
| `build_profile.py` | (새 파일) | 고른 노드 투영 → 성향 군집(support ≥0.5, Louvain, 크기 ≥3)·긴장(opposite_a1 상위 5%)·미확인. 문장 없음, 모든 항목에 질문 번호 | 답(페르소나/CSV) → `data/processed/profile/<이름>/profile.json` | 답이나 엣지가 바뀔 때 |
| `write_profile_md.py` | (새 파일) | LLM(`--llm gemini|groq|local`)이 profile.json만 보고 주장 JSON을 쓰고, 인용 검사(최대 2번 재작성) 후 PROFILE.md 렌더링 | `profile.json` → `PROFILE.md`, `profile_claims.json` | profile.json이 바뀔 때 (Gemini 호출) |
| `verify_profile_claims.py` | (새 파일) | Jev 주장 검증(supported/overgeneralized). 기본은 비용 추정만, 호출은 `--run --allow-jev` | `profile_claims.json` → `claims_verified.json` | 비용 승인 뒤. 참고용 |
| `eval_profile.py` | (새 파일) | 5-fold 비교: B / B+프로필(규칙) / B+프로필+LLM. 질문을 묶어 묻고(`--batch`), 무료 한도용 부분집합(`--per-fold`), `--dry-run`, `--max-calls`. `--no-llm`은 LLM 없이 | 페르소나 답 → `data/processed/profile/ablation_{no_llm|groq}[_k16].{csv,md}`, `folds/` | 공식이 바뀔 때 (Groq k16: 약 30회·12만 토큰) |
| `export_web_data.py` | (새 파일) | 웹 데모용 데이터: 문항, 그래프(엣지 정수화 0.9MB, opposite_a1 p95), 평가 세트 40(E1·E2, seed 42 카테고리 층화)·짧은 모드 50, 페르소나 시연 답. API 없음 | `option_nodes.csv`, `option_edges.csv`, 페르소나 답 → `web/data/{questions,graph,sets}.json`, `sample_<이름>.json` | 문항·엣지가 바뀔 때. **평가 세트는 실사용자 평가를 시작한 뒤 바꾸지 말 것** |
| `export_web_embeddings.py` | (새 파일) | 웹 자유 질문 검색용 300문항 Gemini 임베딩(gemini-embedding-001, 768차원). 무료 분당 한도 때문에 50개씩 61초 간격 | `web/data/questions.json` → `web/data/q_emb.json` | 문항이 바뀔 때 (Gemini 무료 호출 6회) |
| `analyze_web_eval.py` | (새 파일) | 웹 블라인드 평가 결과 JSON 여러 개를 합쳐 조건별 정확도(Wilson CI)와 짝지은 McNemar 비교 | `data/web_eval/raw/*.json`(커밋하지 않음) → `data/web_eval/report.md` | 참여자 결과가 들어올 때 |
| `llm_client.py` | (새 파일) | LLM 공통 모듈: Gemini / Groq(무료, 분당 토큰 제한에 맞춰 대기) / 로컬(OpenAI 호환). 구조화 출력, temperature 0, 응답 캐시 `data/interim/llm_cache.jsonl` | — | 직접 실행하지 않음 |

"예전 이름"은 2026-11-24 작업 기록과 대화에서 쓰던 이름이다. 파일 안 설명의 "n단계"는 처음 작업 지시의 단계 번호를 가리킨다.

## 데이터 사용 규칙
- 페르소나 답변과 흔들린답 파일은 `check_persona_projection.py`에서만 쓴다. 그래프 생성이나 프롬프트·가중치 선택에 쓰지 않는다.
- `label_key.csv`는 라벨러에게 주지 않는다.
- Jev API 키는 `.env`의 `TYPESAFE_API_KEY`에서 읽는다. 키가 없으면 `model="STUB"`인 가짜 응답이 기록되므로 결과의 `model` 값을 확인한다.
