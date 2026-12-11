# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Team "digital clone" project. Users answer 300 four-option questions; a clone should then judge like that person. This repo currently holds **Phase 2: the shared option graph** — 1,200 nodes (300 questions × 4 options) and Jev-judged edges between them. The graph is common to all users; per-user work only marks which nodes a user chose (never recompute relations per user). Communication with the user is in Korean.

## Pipeline (run from `scripts/`, each step reads the previous step's files)

`build_*` scripts build the graph in order; `check_*` scripts validate/analyze and never feed back into the graph. `scripts/README.md` has the full table (inputs/outputs, when to rerun, and each file's old `sN_` name used in earlier notes).

```
python build_1_nodes.py           # data/raw/Aing_최종_질문.csv → data/interim/option_nodes.csv (q001_A … q300_D)
python build_2_embed.py           # bge-m3 embeddings: doc ("질문: … / 선택지: …") and option-text-only
python build_3_candidates.py      # union of doc top-50 + option top-25 per node, same-question pairs excluded → candidate_pairs.csv (58,242)
python build_4_jev_run.py --workers 8   # Jev on every candidate pair; resumable, appends to jev_full_raw.jsonl (costs ~$2.6)
python build_5_edges.py           # → data/processed/option_edges.csv (fails if any candidate lacks a judgment)
python check_jev_prompts.py       # Jev prompt validation batch (50 pairs × prompt conditions + 10 repeat calls), resumable
python check_persona_projection.py   # persona projection check → data/processed/projection/
python check_label_sheet.py       # 100-pair gold-label sheet → data/labels/
python feedback.py --user 김도윤 --question q123 --feedback wrong --actual q123_D [--reason ...] [--llm groq | --no-llm]   # record feedback → answer set + rule-based claim update → data/processed/feedback/<user>/
python feedback.py --user 김도윤 --predict q124   # predict with feedback applied
python eval_feedback.py          # feedback simulation, graph-only (known 100 / test 100 / pool 100, 5 seeds) → data/processed/feedback/eval_feedback.md
python check_opposite_choice.py    # opposite vs opposite_a1 by demo LOO (no API) → data/processed/demo/opposite_choice.md
python check_label_agreement.py   # human labels vs Jev → data/labels/agreement_report.md (only after all 100 pairs are labeled)
python clone_demo.py --persona 김도윤 --question q123   # demo: predict an answer from the other chosen nodes, with evidence edges
python clone_demo.py --eval      # leave-one-out for both personas → data/processed/demo/
python clone_chat_demo.py --eval # reference-style evidence selection without LLM/Jev: A embedding-only vs B +graph (1-hop) → chat_ablation.md; --ask for free text (nearest-question stand-in, loads bge-m3)
python build_profile.py --persona 김도윤   # graph projection → data/processed/profile/<name>/profile.json (no prose, every item cites question IDs)
python write_profile_md.py --name 김도윤 [--llm groq]   # LLM writes claims JSON from profile.json only; citation check, ≤2 rewrites → PROFILE.md
python eval_profile.py [--no-llm | --llm groq --per-fold 16 --batch 8 --max-calls 45] [--dry-run]   # 5-fold: B / B+profile(rule) / B+profile+LLM
python export_web_data.py         # web/data/{questions,graph,sets}.json + persona samples (static web demo; eval set of 40 is fixed — don't regenerate once real users start)
python export_web_embeddings.py   # web/data/q_emb.json: Gemini embeddings of 300 questions for free-text search in the browser (free tier, ~6 min)
python analyze_web_eval.py        # merge exported blind-eval JSONs from data/web_eval/raw/ (gitignored, personal answers) → data/web_eval/report.md
node ../web/test/sim_eval.mjs 김도윤 groq   # run the web blind-eval flow end to end with a persona (uses .env keys)
```

There are no tests or linters. Deps: pandas, numpy, httpx, python-dotenv, networkx, openpyxl; build_2_embed also needs torch (CPU) + sentence-transformers. On Windows set `PYTHONIOENCODING=utf-8` for Korean console output. All CSVs are UTF-8 with BOM (`encoding="utf-8-sig"`).

## Architecture notes

- `web/` is a no-build static demo (HTML + ES modules; Vercel root dir = `web`). State and API keys live only in browser localStorage; keys are never exported. Generation in the web app is Groq only (Gemini generation removed 2026-12-11: free tier ~20 calls/day/model can't finish one cycle). An optional Gemini key is used only to embed free-text chat questions (1 call each); with no key, or on quota or error, search falls back to character 2-gram TF-IDF. `web/js/graph.js` ports the clone_demo score (JS persona LOO = Python 0.447/0.377), build_profile (own deterministic Louvain, clusters differ slightly from networkx) and feedback rules; `clone.js` holds the same prompts as the Python scripts. UI (APP_VERSION web-2) is chat-first: the chat view is home (clone answers in first-person casual speech, with prior turns as context, foldable evidence, and agree/disagree feedback); train/profile/eval/settings are reached from a menu sheet. The chat log is kept in state.chat but excluded from export. Free-text answers get agree/disagree feedback stored in state.notes (exported); all "wrong" notes are kept and the 3 most similar to the current question (Gemini embedding cosine, reusing the query vector; else character 2-gram) go into chat cloneAnswer prompts only (notes never add to the graph), never into llmPicks (blind eval); unanswered nearest questions can be answered inline (answerLog source "chat-near"). Blind eval: lock graph + profile/LLM predictions for E1+E2 → user answers E1 → E1 becomes feedback → re-predict E2 → user answers E2.

- `scripts/llm_client.py` is the only place that talks to an LLM (prose only; picks in the main method come from the graph). `LLM_BACKEND` / `--llm`: `gemini` (`GEMINI_API_KEY`, `GEMINI_MODEL`; 2.5-flash is closed to new users → auto-fallback to gemini-3.5-flash; free tier 20 req/day/model), `groq` (`GROQ_API_KEY`, `GROQ_MODEL` default qwen/qwen3.8-27b; free tier 8,000 tokens/min is also the per-request cap → client throttles, uses compact prompts, json_object mode), `local` (OpenAI-compatible Ollama/llama.cpp; not installed — the user's PC has ~8GB free disk, no GPU). All responses are cached in `data/interim/llm_cache.jsonl` (older `gemini_cache.jsonl` is read too), so reruns resume; `--max-calls` caps live calls. Never print or commit keys.
- `scripts/jev_client.py` is the only place that talks to TypeSafe Jev (`POST https://api.typesafe.ai/v1/systemone`, model pinned to `jev-1.13.0`). It holds the prompt versions (`RELEVANCE`/`DIRECTION` dicts: v0 = presentation wording, v1 = descriptive levels, v2 = "same judgment axis" — rejected), `build_payload`, `edge_weights`, retry/backoff (429/529/5xx, honors `retry-after`), and a **stub mode** that returns same-shape fake answers with `model="STUB"` when no key is present. Key comes from `TYPESAFE_API_KEY` or `.env` (gitignored); never write it anywhere.
- Production edges use **v1 + `other_options`** (the other three options of each question are included in `state`). Weights: `p_relevant = P(rel=3)+P(rel=4)`; `support/opposite/mixed = p_relevant × P(SAME/OPPOSITE/MIXED)`.
- `opposite_a1 = P(rel≥2) × P(OPPOSITE)` is an **experimental** column: v1 relevance under-scores opposite-direction pairs (OPPOSITE pairs mean p_relevant 0.21 vs SAME 0.45), so `opposite` is tiny. **Decision (2026-12-09, `data/labels/agreement_report.md`): use `opposite_a1`** for opposite edges (**rechecked 2026-12-10**: the labels are now treated as *preliminary* — one labeler, labeled before the guide was absorbed, criteria drifted per the labeler — so label-vs-Jev numbers are reference only. `check_opposite_choice.py` compared full-graph LOO: support−opposite vs support−opposite_a1 shows no meaningful difference (both personas pooled, McNemar top-1 p=0.24, top-2 p=0.67), so `opposite_a1` stays the default as a weak, provisional choice — selected on the same synthetic personas used for evaluation, no held-out set; next step is relabeling by ≥2 people with inter-annotator kappa before comparing with Jev). Original label rationale: — it ranks the human 낮아짐 pairs better (AUC 0.74 vs 0.65 on 100 pairs; 0.72 vs 0.59 on the 80 main pairs) and catches 15 of 19 at ≥0.2 vs 7 for `opposite`, but it fires on many unrelated pairs, so use it as a ranking or with a stricter threshold. Caveats: one labeler, n=100, CIs overlap. The same report shows Jev relevance barely tracks the human relevance label (AUC ~0.55, Spearman ~0.11), while direction agrees fairly (~72%, κ≈0.4); edge weights and prompts were not changed.
- Jev is **not deterministic** (same payload → probabilities differ by up to ~0.1); a pinned version does not reproduce the same graph.
- Resumability: build_4_jev_run / check_jev_prompts skip pairs already present in their `.jsonl`; build_4 writes unrecoverable failures to `jev_full_failures.jsonl` and a rerun retries them. Don't run build_4 on two machines at once (the folder is OneDrive-synced).
- Embedding model is pinned by HF commit in `embeddings_meta.json`; build_3_candidates asserts node order matches it.

## Data-use rules (important)

- `data/raw/Aing_페르소나_답변.csv` (two synthetic personas) is used **only** for evaluation (check_persona_projection, clone_demo `--eval`/demo input) — never in graph building or to tune the demo formula.
- `data/raw/Aing_답변_채점용_흔들린답.csv` marks intentionally "shaken" answers; it is grading data. Use it only for the check_persona_projection comparison and the clone_demo shaken/not-shaken breakdown (reporting only). Do **not** use it (or the persona definition doc) to choose prompts, weights, or thresholds — that leaks the answer key.
- `data/labels/label_key.csv` holds Jev/cosine values for the labeling items; labelers must not see it, and the labeling guide must not be revised while looking at it. Guide: `docs/labeling_guide.md`. Labels use relevance **0–2** (0 unrelated, 1 slight, 2 clear) + direction (높아짐/낮아짐/판단 불가); for comparison with Jev they can be binarized as 0 vs ≥1, and label 2 roughly corresponds to Jev rel 3–4 (`p_relevant`).
- Profile building must not use the shaken-answers file or the persona definition doc. `verify_profile_claims.py` (Jev claim check) is implemented but not run (cost not approved; ~$0.002 for both personas) and is advisory only given relevance AUC 0.55. The Jev rerank step (ablation C) in clone_chat_demo is deliberately not implemented: it needs paid Jev calls and the user has not approved that cost yet — ask before adding it.
- Profile eval result (2026-12-10, `data/processed/profile/ablation_groq_k16.md`, Groq qwen3.8-27b, 16 pre-declared questions per fold, n=80/persona): B+profile+LLM is not consistently better than B (김도윤 top-2 0.69→0.81, p=0.03; 박서연 top-2 0.71→0.60; top-1 differences n.s.). Rule-based profile boost: no gain. Full-data PROFILE.md files were written by Gemini; fold profiles by Groq.
- Feedback (2026-12-10, minimal version): feedback answers override the persona/CSV answers in `feedback.py` only (clone_demo/clone_chat_demo `--eval` never read feedback, so persona evals stay clean). Claim update rules are fixed (opposite_a1 ≥ p95 → counter, support ≥ 0.5 → evidence, principle demoted to condition when counters ≥ evidence/2); the LLM only rewords changed claims. Updated profiles live in `data/processed/feedback/<user>/`; the original profile dir is untouched. Simulation result: graph-only feedback = extra answers and gives ~no gain (accuracy saturates near 100 known answers; wrong-only feedback no better than random).
- Design principles from the team deck: unchosen option ≠ dislike (projection uses only chosen nodes); judgments by Jev, prose by an LLM; don't infer things not in the record.
