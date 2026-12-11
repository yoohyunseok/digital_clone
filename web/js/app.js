// 디지털 클론 정적 웹 데모. 상태는 localStorage에만 저장한다 (키는 따로, 내보내기에 넣지 않음).
import { LETTERS, isLetter, makeGraph, predict, buildProfile, contributions, chosenNodes, evidenceForQuestion, item, nodeOf } from "./graph.js";
import { LLM, DEFAULTS, embedQuery } from "./llm.js";
import { writeProfile, renderProfileMd, llmPicks, cloneAnswer, applyFeedback, makeBigramIndex, embSims, KINDS } from "./clone.js";

const APP_VERSION = "web-1";
const SKEY = "dc_state_v1", KKEY = "dc_keys_v1";
const MIN_TRAIN = 50;
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const now = () => new Date().toISOString();
const today = () => new Date().toISOString().slice(0, 10);

// ---------- 상태 ----------
const blankEval = () => ({ r1: null, e1: {}, fb: null, r2: null, e2: {}, done: false });
const blank = () => ({ kind: "digital-clone-state", version: 1, name: "", mode: "short", answers: {}, answerLog: {},
  profile: null, feedback: [], eval: blankEval(), usage: { calls: 0, input: 0, output: 0, byDay: {} }, errors: [], created_at: now() });
let S = Object.assign(blank(), JSON.parse(localStorage.getItem(SKEY) || "{}"));
let K = Object.assign({ backend: "gemini", geminiKey: "", groqKey: "", geminiModel: "", groqModel: "" }, JSON.parse(localStorage.getItem(KKEY) || "{}"));
const save = () => localStorage.setItem(SKEY, JSON.stringify(S));
const saveKeys = () => localStorage.setItem(KKEY, JSON.stringify(K));
const ui = { tab: "survey", cur: 0, chat: [], busy: "", evalIdx: 0 };

let G, SETS, QEMB = null, bigram;
const evalQids = () => [...SETS.eval_E1, ...SETS.eval_E2];
const isEvalQ = (q) => SETS.eval_E1.includes(q) || SETS.eval_E2.includes(q);
const Q = (qid) => G.qs[G.qIndex[qid]];
const optText = (qid, l) => Q(qid).opts[LETTERS.indexOf(l)];
const trainQids = () => (S.mode === "short" ? SETS.short : G.qs.map((q) => q.qid).filter((q) => !isEvalQ(q)));
const chip = (qid) => {
  if (!/^q\d{3}$/.test(qid)) return `<span class="chip" title="피드백 기록">${esc(qid)}</span>`;
  const a = S.answers[qid];
  return `<span class="chip" title="${esc(Q(qid).q)}\n→ ${esc(a ? optText(qid, a) : "(답 없음)")}">${qid}</span>`;
};

function llm() {
  return new LLM(K, (u) => {
    const d = (S.usage.byDay[today()] ||= {});
    d[u.model] = (d[u.model] || 0) + 1;
    S.usage.calls++; S.usage.input += u.input; S.usage.output += u.output;
    save(); showUsage();
  });
}
function showUsage() {
  const d = S.usage.byDay[today()] || {};
  $("#usage").textContent = ` · 오늘 LLM 호출: ${Object.entries(d).map(([m, n]) => `${m} ${n}회`).join(", ") || "0회"}`;
}

async function busy(label, fn) {
  ui.busy = label; render();
  try { await fn(); ui.err = ""; } catch (e) {
    console.error(e); ui.err = String(e.message || e);
    // 실패도 기록해 내보내기에 남긴다 (어느 단계에서 멈췄는지 나중에 알 수 있게). 키는 오류 문구에 들어가지 않는다.
    (S.errors ||= []).push({ t: now(), tab: ui.tab, action: label, backend: K.backend, message: ui.err.slice(0, 500) });
    S.errors = S.errors.slice(-50); save();
  }
  ui.busy = ""; render();
}

// ---------- 공통 계산 ----------
function profileMd() { return S.profile?.claims ? renderProfileMd(S.profile.claims, S.profile.n_answers) : ""; }
function reproject() {
  const graph = buildProfile(G, S.answers);
  S.profile = Object.assign(S.profile || { changelog: [] }, { graph, graph_built_at: now(), n_answers: graph.n_answers });
}
function addFeedbackRecord(qid, predicted, actual, reason, source) {
  const fb = { id: `f${String(S.feedback.length + 1).padStart(3, "0")}`, qid, predicted, verdict: predicted === actual ? "correct" : "wrong",
    actual, reason, oldAnswer: S.answers[qid] || null, source, t: now() };
  S.feedback.push(fb);
  S.answers[qid] = actual;
  S.answerLog[qid] = { t: fb.t, source: "feedback" };
  return fb;
}
async function updateClaims(fbs, useLlm) {
  if (!S.profile?.claims) return [];
  const log = await applyFeedback(G, S.profile.claims, fbs, S.answers, useLlm ? llm() : null);
  const ids = fbs.map((f) => f.id).join(",");
  S.profile.changelog.push(...(log.length ? log.map((r) => ({ ...r, feedback: ids, t: now() })) : [{ feedback: ids, claim: null, change: "바뀐 주장 없음", t: now() }]));
  reproject();
  return log;
}

// ---------- 화면 ----------
function render() {
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === ui.tab));
  const view = { settings: vSettings, survey: vSurvey, profile: vProfile, chat: vChat, eval: vEval, data: vData }[ui.tab];
  $("#main").innerHTML = (ui.busy ? `<div class="card warn">${esc(ui.busy)}…</div>` : "") + (ui.err ? `<div class="card err">${esc(ui.err)}</div>` : "") + view();
  showUsage();
}

function vSettings() {
  return `<h2>LLM 키</h2><div class="card">
  <p class="small muted">키 하나만 있으면 됩니다. Gemini가 기본이고(문장 작성 + 새 질문 검색 임베딩), Groq는 선택입니다. 키는 이 브라우저에만 저장되고 내보내기 파일에도 들어가지 않습니다.
  무료 한도: Gemini는 모델당 하루 약 20회, Groq는 분당 약 8,000토큰입니다(바뀔 수 있음). 블라인드 평가 한 번에 약 10회 쓰입니다.</p>
  <label>사용할 LLM</label><select id="backend"><option value="gemini" ${K.backend === "gemini" ? "selected" : ""}>Gemini (기본)</option><option value="groq" ${K.backend === "groq" ? "selected" : ""}>Groq</option></select>
  <label>Gemini API 키 <a class="small" href="https://aistudio.google.com/apikey" target="_blank" rel="noopener">발급</a></label><input type="password" id="geminiKey" value="${esc(K.geminiKey)}" autocomplete="off">
  <label>Gemini 모델</label><input type="text" id="geminiModel" placeholder="${DEFAULTS.geminiModel}" value="${esc(K.geminiModel)}">
  <label>Groq API 키 (선택) <a class="small" href="https://console.groq.com/keys" target="_blank" rel="noopener">발급</a></label><input type="password" id="groqKey" value="${esc(K.groqKey)}" autocomplete="off">
  <label>Groq 모델</label><input type="text" id="groqModel" placeholder="${DEFAULTS.groqModel}" value="${esc(K.groqModel)}">
  <div class="row" style="margin-top:12px"><button class="btn primary" data-act="saveKeys">저장</button><button class="btn" data-act="testKey">연결 확인 (호출 1회)</button><button class="btn" data-act="clearKeys">키 지우기</button></div>
  </div>
  <h2>이름과 응답 모드</h2><div class="card">
  <label>이름(내보내기 파일에 들어감, 별명 가능)</label><input type="text" id="name" value="${esc(S.name)}">
  <label>응답 모드</label><select id="mode"><option value="short" ${S.mode === "short" ? "selected" : ""}>짧은 모드 (${SETS.short.length}문항)</option><option value="full" ${S.mode === "full" ? "selected" : ""}>전체 (${G.qs.length - evalQids().length}문항)</option></select>
  <p class="small muted">300문항 중 ${evalQids().length}문항은 블라인드 평가용으로 떼어 두어 응답 탭에 나오지 않습니다. 짧은 모드로 시작해 나중에 전체로 바꿔도 답은 이어집니다.</p>
  <button class="btn" data-act="saveName">저장</button></div>`;
}

function vSurvey() {
  const qids = trainQids(), n = qids.filter((q) => S.answers[q]).length;
  ui.cur = Math.min(ui.cur, qids.length - 1);
  const qid = qids[ui.cur], q = Q(qid), a = S.answers[qid];
  return `<h2>문항 응답 <span class="muted small">${S.mode === "short" ? "짧은 모드" : "전체"} · ${n}/${qids.length} 답함</span></h2>
  <div class="bar"><div style="width:${(100 * n) / qids.length}%"></div></div>
  <div class="card"><div class="muted small">${ui.cur + 1}번째 · ${qid} · ${esc(q.cat)}</div>
  <h3>${esc(q.title)}</h3><p>${esc(q.q)}</p>
  ${q.opts.map((t, i) => `<button class="opt ${a === LETTERS[i] ? "sel" : ""}" data-act="answer" data-l="${LETTERS[i]}">${LETTERS[i]}. ${esc(t)}</button>`).join("")}
  <div class="row" style="margin-top:10px"><button class="btn" data-act="prev" ${ui.cur ? "" : "disabled"}>← 이전</button><button class="btn" data-act="next">다음 →</button><button class="btn" data-act="nextEmpty">다음 미응답</button></div></div>
  <p class="small muted">고르면 바로 저장되고 다음 문항으로 넘어갑니다. 정답은 없습니다. 실제로 그 상황이라면 할 법한 쪽을 골라 주세요.</p>`;
}

function vProfile() {
  const n = Object.keys(S.answers).length, p = S.profile;
  const stale = p?.claims_n_answers && p.claims_n_answers !== n;
  let h = `<h2>프로필</h2><div class="card"><p class="small muted">1) 그래프 투영(무료, 즉시): 고른 선택끼리 함께 고르는 묶음(성향), 반대 관계(조건 후보), 연결 없는 선택(미확인)을 찾습니다.
  2) LLM이 그 결과만 보고 주장을 쓰고, 모든 주장에 근거 문항 번호를 답니다. 번호에 마우스를 올리면 그 질문과 내 답이 보입니다.</p>
  <div class="row"><button class="btn" data-act="project">그래프 투영</button><button class="btn primary" data-act="writeProfile" ${n < MIN_TRAIN ? "disabled" : ""}>LLM으로 프로필 쓰기</button>
  <span class="small muted">답 ${n}개${n < MIN_TRAIN ? ` (최소 ${MIN_TRAIN}개 필요)` : ""}</span></div>
  ${stale ? `<p class="warn small">프로필을 쓴 뒤 답이 바뀌었습니다(${p.claims_n_answers} → ${n}). 다시 쓰면 피드백으로 고친 내용은 사라집니다.</p>` : ""}</div>`;
  if (p?.claims) {
    h += `<h2>주장 <span class="small muted">${esc(p.model || "")} · ${esc((p.claims_at || "").slice(0, 16))}</span></h2><div class="card">`;
    for (const [kind, title] of Object.entries(KINDS)) {
      const cs = p.claims.filter((c) => c.kind === kind);
      if (!cs.length) continue;
      h += `<h3>${title}</h3><ul>${cs.map((c) => `<li>${esc(c.text)}${c.note ? ` <span class="warn small">[${esc(c.note)}]</span>` : ""}<br><span class="small muted">근거 ${c.evidence_ids.map(chip).join("")}${c.counter_ids.length ? ` · 반례 ${c.counter_ids.map(chip).join("")}` : ""}</span></li>`).join("")}</ul>`;
    }
    h += `</div>`;
    if (p.changelog?.length) h += `<details class="card"><summary>피드백 변경 기록 (${p.changelog.length})</summary><ul class="small">${p.changelog.map((r) => `<li>${esc(r.feedback)} → ${r.claim == null ? esc(r.change) : `주장 ${r.claim + 1}: ${esc(r.change)}${r.before !== r.after ? `<br>전: ${esc(r.before)}<br>후: ${esc(r.after)}` : ""}`}</li>`).join("")}</ul></details>`;
  }
  if (p?.graph) {
    const gp = p.graph;
    h += `<details class="card"><summary>그래프 투영 결과: 성향 ${gp.tendencies.length}개, 긴장 ${gp.tensions.length}쌍, 미확인 ${gp.unconfirmed.reduce((s, u) => s + u.count, 0)}개</summary>
    ${gp.tendencies.map((t) => `<h3>${t.id} · 선택 ${t.size}개 · ${esc(Object.keys(t.categories).join(", "))}</h3><ul class="small">${t.evidence.map((e) => `<li>${chip(e.qid)} ${esc(e.question.slice(0, 50))}… → <b>${esc(e.chosen)}</b></li>`).join("")}</ul>`).join("")}
    <h3>긴장 (반대 관계, opposite_a1 ≥ ${G.oppT})</h3><ul class="small">${gp.tensions.map((c) => `<li>${chip(c.a.qid)} ${esc(c.a.chosen)} ↔ ${chip(c.b.qid)} ${esc(c.b.chosen)} (${c.opposite_a1})</li>`).join("")}</ul></details>`;
  }
  return h;
}

function vChat() {
  const evalOpen = !S.eval.done;
  return `<h2>클론 채팅</h2><div class="card"><p class="small muted">기존 문항 번호(예: q123)를 넣으면 그래프가 내 다른 답으로 선택을 예측하고 근거를 보여 줍니다(그 문항의 내 답은 빼고 계산).
  자유 질문은 가장 가까운 기존 문항을 찾아 그 답들을 근거로 LLM이 답합니다. ${evalOpen ? "블라인드 평가가 끝나기 전에는 평가 문항을 묻지 않습니다." : ""}</p>
  <div class="row"><input type="text" id="ask" placeholder="q123 또는 자유 질문 (예: 친구가 큰돈을 빌려 달라고 하면?)" style="flex:1"><button class="btn primary" data-act="ask">묻기</button><button class="btn" data-act="askRandom">아직 안 답한 문항</button></div></div>
  ${ui.chat.map((m, i) => m.role === "user" ? `<div class="msg user"><div class="bubble">${esc(m.text)}</div></div>` : `<div class="msg"><div class="bubble">${m.html}${m.fb ? feedbackForm(m, i) : ""}</div></div>`).join("")}`;
}

function feedbackForm(m, i) {
  if (m.fbDone) return `<p class="small ok">피드백 반영됨: ${esc(m.fbDone)}</p>`;
  return `<div class="small" style="margin-top:8px;border-top:1px solid var(--line);padding-top:8px">이 예측이 맞나요?
  <div class="row"><button class="btn" data-act="fbOk" data-i="${i}">맞아요</button>
  <select id="fbActual${i}" style="width:auto">${[...LETTERS].map((l) => `<option value="${l}" ${l === (S.answers[m.qid] || "") ? "selected" : ""}>${l}. ${esc(optText(m.qid, l).slice(0, 24))}</option>`).join("")}</select>
  <input type="text" id="fbReason${i}" placeholder="이유 (선택)" style="flex:1;min-width:140px"><button class="btn" data-act="fbWrong" data-i="${i}">실제로는 이걸 골라요</button></div>
  <label style="font-weight:400"><input type="checkbox" id="fbLlm${i}" ${S.profile?.claims ? "checked" : "disabled"}> 바뀐 주장 문장을 LLM으로 고치기 (호출 1회)</label></div>`;
}

function evalRows(qids, rec) {
  return qids.map((q) => {
    const ans = (S.eval.e1[q] || S.eval.e2[q])?.choice, r1 = S.eval.r1?.preds[q], r2 = S.eval.r2?.preds[q];
    const cell = (l) => !l ? "–" : `<span class="${!ans ? "" : l === ans ? "ok" : "bad"}">${l}</span>`;
    return `<tr><td>${q}</td><td>${ans || "–"}</td><td>${cell(r1?.graph.pick)}</td><td>${cell(r1?.llm.first)}</td><td>${r2 ? cell(r2.graph.pick) : ""}</td><td>${r2 ? cell(r2.llm.first) : ""}</td></tr>`;
  }).join("");
}

function evalSummary(E) {
  const acc = (qids, get) => {
    const xs = qids.filter((q) => (E.e1[q] || E.e2[q])).map((q) => { const a = (E.e1[q] || E.e2[q]).choice, p = get(q); return [p?.[0] === a, p?.includes(a)]; });
    return xs.length ? { n: xs.length, top1: xs.filter((x) => x[0]).length / xs.length, top2: xs.filter((x) => x[1]).length / xs.length } : null;
  };
  const gp = (r) => (r.graph.pick ? [r.graph.pick, r.graph.top2[1]] : [null, null]); // 근거 부족은 틀린 것으로 센다
  const g1 = (q) => E.r1?.preds[q] && gp(E.r1.preds[q]);
  const l1 = (q) => E.r1?.preds[q] && [E.r1.preds[q].llm.first, E.r1.preds[q].llm.second];
  const g2 = (q) => E.r2?.preds[q] && gp(E.r2.preds[q]);
  const l2 = (q) => E.r2?.preds[q] && [E.r2.preds[q].llm.first, E.r2.preds[q].llm.second];
  const all = [...SETS.eval_E1, ...SETS.eval_E2];
  return [["그래프만 (E1+E2)", acc(all, g1)], ["프로필+LLM (E1+E2)", acc(all, l1)],
    ["그래프만, 피드백 전 (E2)", acc(SETS.eval_E2, g1)], ["그래프만, 피드백 후 (E2)", acc(SETS.eval_E2, g2)],
    ["프로필+LLM, 피드백 전 (E2)", acc(SETS.eval_E2, l1)], ["프로필+LLM, 피드백 후 (E2)", acc(SETS.eval_E2, l2)]];
}

function vEval() {
  const E = S.eval, nTrain = Object.keys(S.answers).filter((q) => !isEvalQ(q)).length;
  const ready = nTrain >= MIN_TRAIN && S.profile?.claims;
  const step = (n, done, text) => `<div class="step ${done ? "done" : ""}"><span class="n">${done ? "✓" : n}</span><span>${text}</span></div>`;
  let h = `<h2>블라인드 평가</h2><div class="card small"><p>학습에 쓰지 않은 ${evalQids().length}문항(E1 ${SETS.eval_E1.length} + E2 ${SETS.eval_E2.length})으로 클론을 시험합니다. 클론이 <b>먼저 예측을 잠근 뒤</b> 내가 답하고, 나중에 비교합니다.
  E1 답은 피드백으로 클론에 반영되고, E2로 피드백 전후를 비교합니다. 조건: 그래프만 / 프로필+LLM / 피드백 후.</p>
  ${step(1, nTrain >= MIN_TRAIN, `학습 문항 ${MIN_TRAIN}개 이상 답하기 (지금 ${nTrain}개)`)}
  ${step(2, !!S.profile?.claims, "프로필 탭에서 LLM 프로필 쓰기")}
  ${step(3, !!E.r1, `1차 예측 잠그기: ${evalQids().length}문항 그래프 + 프로필·LLM`)}
  ${step(4, E.r1 && SETS.eval_E1.every((q) => E.e1[q]), `E1 ${SETS.eval_E1.length}문항 답하기 (답한 뒤 클론 예측과 비교, 다르면 이유를 적을 수 있음)`)}
  ${step(5, !!E.fb, "E1 답을 피드백으로 반영 (답 추가 + 프로필 주장 갱신)")}
  ${step(6, !!E.r2, `2차 예측 잠그기: E2 ${SETS.eval_E2.length}문항`)}
  ${step(7, E.done, `E2 ${SETS.eval_E2.length}문항 답하기 → 결과`)}</div>`;
  if (!ready) return h + `<p class="muted">1·2단계를 먼저 끝내 주세요.</p>`;
  if (!E.r1) return h + `<button class="btn primary" data-act="lockR1">1차 예측 잠그기 (LLM 호출 약 ${K.backend === "groq" ? 10 : 4}회)</button>`;
  const e1Left = SETS.eval_E1.filter((q) => !E.e1[q]);
  if (e1Left.length) return h + evalQuestion(e1Left[0], "e1", SETS.eval_E1.length - e1Left.length, SETS.eval_E1.length);
  if (!E.fb) return h + evalReview(SETS.eval_E1) + `<button class="btn primary" data-act="applyEvalFb">E1 피드백 반영 (LLM 호출 1회)</button>`;
  if (!E.r2) return h + `<button class="btn primary" data-act="lockR2">2차 예측 잠그기 (LLM 호출 약 ${K.backend === "groq" ? 5 : 2}회)</button>`;
  const e2Left = SETS.eval_E2.filter((q) => !E.e2[q]);
  if (e2Left.length) return h + evalQuestion(e2Left[0], "e2", SETS.eval_E2.length - e2Left.length, SETS.eval_E2.length);
  return h + `<h2>결과</h2><div class="card"><table><tr><th>조건</th><th>n</th><th>top-1</th><th>top-2</th></tr>
  ${evalSummary(E).map(([name, r]) => `<tr><td>${name}</td><td>${r?.n ?? "–"}</td><td>${r ? r.top1.toFixed(2) : "–"}</td><td>${r ? r.top2.toFixed(2) : "–"}</td></tr>`).join("")}</table>
  <p class="small muted">무작위로 고르면 top-1 0.25, top-2 0.50. 한 사람당 20~40문항이라 차이가 수 문항이면 우연일 수 있습니다. 여러 사람 결과는 데이터 탭에서 내보낸 JSON을 scripts/analyze_web_eval.py로 합칩니다.</p>
  <div class="row"><button class="btn primary" data-act="export">결과 내보내기 (JSON)</button><button class="btn" data-act="resetEval">평가 초기화</button></div></div>
  <details class="card"><summary>문항별</summary><table><tr><th>문항</th><th>내 답</th><th>그래프 1차</th><th>LLM 1차</th><th>그래프 2차</th><th>LLM 2차</th></tr>${evalRows(evalQids())}</table></details>`;
}

function evalQuestion(qid, part, done, total) {
  const q = Q(qid);
  return `<div class="card"><div class="muted small">${part.toUpperCase()} ${done + 1}/${total} · ${qid} · ${esc(q.cat)} · 클론 예측은 이미 잠겨 있습니다</div>
  <h3>${esc(q.title)}</h3><p>${esc(q.q)}</p>
  ${q.opts.map((t, i) => `<button class="opt" data-act="evalAnswer" data-part="${part}" data-q="${qid}" data-l="${LETTERS[i]}">${LETTERS[i]}. ${esc(t)}</button>`).join("")}</div>
  ${part === "e1" && done ? evalReview(SETS.eval_E1.filter((q2) => S.eval.e1[q2]).slice(-1)) : ""}`;
}

function evalReview(qids) {
  return qids.map((q) => {
    const a = S.eval.e1[q], p = S.eval.r1.preds[q];
    return `<div class="card small"><b>${q}</b> 내 답 ${a.choice}. ${esc(optText(q, a.choice))}<br>클론: 그래프 ${p.graph.pick || "근거 부족"}, 프로필+LLM ${p.llm.first || "–"}
    ${p.graph.pick !== a.choice || p.llm.first !== a.choice ? `<input type="text" data-reason="${q}" value="${esc(a.reason || "")}" placeholder="클론과 다르게 고른 이유 (선택, 피드백으로 쓰임)">` : `<span class="ok"> · 둘 다 맞음</span>`}</div>`;
  }).join("");
}

function vData() {
  const n = Object.keys(S.answers).length;
  return `<h2>데이터</h2><div class="card"><p class="small muted">내보내기 파일에는 이름, 답, 프로필, 피드백, 평가 기록, LLM 사용량, 실패한 작업의 오류 메시지(지금 ${(S.errors || []).length}개)가 들어가고 API 키는 들어가지 않습니다.</p>
  <div class="row"><button class="btn primary" data-act="export">내보내기 (JSON)</button><label class="btn" style="margin:0;font-weight:400">가져오기<input type="file" id="importFile" accept=".json" hidden></label></div></div>
  <div class="card"><h3>시연용 예시</h3><p class="small muted">가상 페르소나의 답을 불러옵니다(평가 문항 ${evalQids().length}개 답은 학습에서 빼고 넣음). 지금 데이터는 덮어씁니다.</p>
  <div class="row"><button class="btn" data-act="sample" data-n="김도윤">김도윤</button><button class="btn" data-act="sample" data-n="박서연">박서연</button></div></div>
  <div class="card"><h3>초기화</h3><p class="small muted">답 ${n}개, 피드백 ${S.feedback.length}개를 지웁니다. 먼저 내보내기를 권합니다.</p><button class="btn" data-act="resetAll">모두 지우기</button></div>`;
}

// ---------- 동작 ----------
function exportJson() {
  const out = { ...S, kind: "digital-clone-export", app_version: APP_VERSION, exported_at: now(),
    sets: { seed: SETS.seed, eval_E1: SETS.eval_E1, eval_E2: SETS.eval_E2 }, graph_opp_t: G.oppT };
  const url = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], { type: "application/json" }));
  const a = Object.assign(document.createElement("a"), { href: url, download: `digital-clone_${S.name || "user"}_${today()}.json` });
  a.click(); URL.revokeObjectURL(url);
}

function importObj(o, msgPrefix = "") {
  if (!o || !["digital-clone-export", "digital-clone-state"].includes(o.kind) || typeof o.answers !== "object") throw new Error("디지털 클론 내보내기 파일이 아닙니다.");
  const answers = {}, held = [];
  for (const [q, l] of Object.entries(o.answers)) {
    if (!(q in G.qIndex) || !isLetter(l)) continue;
    if (isEvalQ(q) && !o.eval?.done) { held.push(q); continue; } // 평가 전에는 평가 문항 답을 학습에 넣지 않는다
    answers[q] = l;
  }
  S = Object.assign(blank(), o.eval || o.profile ? o : {}, { kind: "digital-clone-state", name: o.name || "", answers });
  delete S.exported_at; delete S.sets; delete S.app_version; delete S.graph_opp_t;
  save();
  return `${msgPrefix}답 ${Object.keys(answers).length}개를 불러왔습니다.${held.length ? ` 평가 문항 ${held.length}개 답은 학습에서 뺐습니다.` : ""}`;
}

async function retrieve(text) {
  let sims, how;
  if (QEMB && K.geminiKey) {
    try { sims = embSims(QEMB, await embedQuery(K.geminiKey, `질문: ${text}`, QEMB)); how = `Gemini 임베딩(${QEMB.model})`; } catch (e) { console.warn(e); }
  }
  if (!sims) { sims = bigram(text); how = "글자 2-gram 유사도"; }
  const order = sims.map((s, i) => [s, G.qs[i].qid]).filter(([, q]) => S.eval.done || !isEvalQ(q)).sort((a, b) => b[0] - a[0]);
  return { order, how };
}

function graphHtml(qid, p) {
  const q = Q(qid), chosen = new Set(chosenNodes(G, S.answers, qid));
  const rows = [0, 1, 2, 3].sort((a, b) => p.scores[b] - p.scores[a]).map((o) => `<tr><td>${LETTERS[o]}${LETTERS[o] === p.pick ? " ←" : ""}</td><td>${p.scores[o] >= 0 ? "+" : ""}${p.scores[o].toFixed(2)}</td><td>${p.nEdges[o]}</td><td>${esc(q.opts[o])}</td></tr>`).join("");
  let ev = "";
  if (p.pick) {
    const cs = contributions(G, nodeOf(G, qid, p.pick), chosen);
    const pos = cs.filter((c) => c.w > 0).sort((a, b) => b.w - a.w).slice(0, 5), neg = cs.filter((c) => c.w < 0).sort((a, b) => a.w - b.w).slice(0, 3);
    const li = (c) => { const it = item(G, c.node); return `<li>${c.w >= 0 ? "+" : ""}${c.w.toFixed(2)} ${chip(it.qid)} ${esc(it.question.slice(0, 40))}… → <b>${esc(it.chosen)}</b></li>`; };
    ev = `<p class="small"><b>근거</b> (예측을 밀어 준 내 답)</p><ul class="small">${pos.map(li).join("")}</ul>${neg.length ? `<p class="small"><b>반대 근거</b></p><ul class="small">${neg.map(li).join("")}</ul>` : ""}`;
  }
  const actual = S.answers[qid];
  return `<b>${qid}</b> ${esc(q.q)}<table class="small"><tr><th></th><th>점수</th><th>연결</th><th>선택지</th></tr>${rows}</table>
  <p>그래프 예측: <b>${p.pick ? `${p.pick}. ${esc(optText(qid, p.pick))}` : "근거 부족 (답하지 않음)"}</b> · 확신 ${p.confidence} · 근거로 쓴 내 답 ${p.nChosen}개${actual ? ` · 기록된 내 답: ${actual}` : ""}</p>${ev}`;
}

function answerHtml(out) {
  const li = (e) => `<li>${chip(e.qid)} ${esc(e.why)}</li>`;
  return `<div style="margin-top:8px;border-top:1px solid var(--line);padding-top:8px"><b>클론 답변</b>${out.predicted_choice ? ` (${out.predicted_choice}, 확신 ${esc(out.confidence)})` : ` (확신 ${esc(out.confidence)})`}<p>${esc(out.answer)}</p>
  ${out.evidence?.length ? `<p class="small"><b>근거</b></p><ul class="small">${out.evidence.map(li).join("")}</ul>` : ""}
  ${out.counterevidence?.length ? `<p class="small"><b>반대 근거</b></p><ul class="small">${out.counterevidence.map(li).join("")}</ul>` : ""}
  ${out.follow_up ? `<p class="small muted">되묻기: ${esc(out.follow_up)}</p>` : ""}</div>`;
}

async function ask(text) {
  text = text.trim();
  if (!text) return;
  if (Object.keys(S.answers).length < 10) throw new Error("먼저 문항에 10개 이상 답해 주세요.");
  ui.chat.push({ role: "user", text });
  const m = /^q\d{3}$/i.test(text) ? text.toLowerCase() : null;
  const md = profileMd();
  const canLlm = !!(K.backend === "groq" ? K.groqKey : K.geminiKey);
  if (m) {
    if (!(m in G.qIndex)) throw new Error(`없는 문항: ${m}`);
    if (isEvalQ(m) && !S.eval.done) { ui.chat.push({ role: "clone", html: `${m}은 블라인드 평가 문항이라 평가가 끝난 뒤에 물어볼 수 있어요.` }); return; }
    const p = predict(G, m, S.answers);
    const msg = { role: "clone", qid: m, pick: p.pick, fb: !!p.pick, html: graphHtml(m, p) };
    ui.chat.push(msg); render();
    if (canLlm && md) {
      const out = await cloneAnswer(llm(), md, { text: Q(m).q, options: Q(m).opts }, evidenceForQuestion(G, m, S.answers, llm().compact ? 8 : 10), p.pick && { letter: p.pick, confidence: p.confidence });
      msg.html += answerHtml(out);
    } else msg.html += `<p class="small muted">${md ? "LLM 키를 넣으면" : "프로필을 쓰면"} 클론이 문장으로 답합니다.</p>`;
    return;
  }
  const { order, how } = await retrieve(text);
  const near = order.slice(0, 3);
  let html = `<p class="small muted">가까운 기존 문항 (${how}): ${near.map(([s, q]) => `${chip(q)} ${esc(Q(q).title)} (${s.toFixed(2)})`).join(", ")}<br>※ 새 질문 자체를 그래프로 판정하지는 않습니다. 가까운 문항에 대한 내 답을 근거로 씁니다.</p>`;
  const evidence = order.filter(([, q]) => S.answers[q]).slice(0, 10).map(([, q]) => item(G, nodeOf(G, q, S.answers[q])));
  const msg = { role: "clone", html };
  ui.chat.push(msg); render();
  if (!canLlm || !md) { msg.html += `<p class="small muted">${md ? "LLM 키를 넣으면" : "프로필을 쓰면"} 클론이 이 근거로 답합니다.</p>`; return; }
  msg.html += answerHtml(await cloneAnswer(llm(), md, { text }, evidence));
}

async function lockRound(which) {
  const qids = which === "r1" ? evalQids() : SETS.eval_E2;
  const ans = Object.fromEntries(Object.entries(S.answers).filter(([q]) => !isEvalQ(q) || (which === "r2" && SETS.eval_E1.includes(q))));
  const preds = {};
  for (const q of qids) { const p = predict(G, q, ans); preds[q] = { graph: { pick: p.pick, top2: p.top2, scores: p.scores.map((x) => +x.toFixed(3)), confidence: p.confidence } }; }
  const L = llm(), md = profileMd();
  const picks = await llmPicks(L, G, md, qids, ans, (i, n) => { ui.busy = `프로필+LLM 예측 ${i}/${n}`; render(); });
  for (const q of qids) preds[q].llm = picks[q];
  S.eval[which] = { t: now(), model: L.model, backend: L.backend, n_answers: Object.keys(ans).length, profile_md: md, preds };
  save();
}

async function applyEvalFeedback() {
  const fbs = SETS.eval_E1.map((q) => {
    const a = S.eval.e1[q];
    return addFeedbackRecord(q, S.eval.r1.preds[q].graph.pick, a.choice, a.reason || "", "eval-E1");
  });
  const log = await updateClaims(fbs, true);
  S.eval.fb = { t: now(), n: fbs.length, changed_claims: log.length, rewritten: log.some((r) => r.rewritten) };
  save();
}

const actions = {
  saveKeys() { for (const k of ["geminiKey", "groqKey", "geminiModel", "groqModel"]) K[k] = $(`#${k}`).value.trim(); K.backend = $("#backend").value; saveKeys(); ui.err = ""; render(); },
  clearKeys() { K = { backend: "gemini", geminiKey: "", groqKey: "", geminiModel: "", groqModel: "" }; saveKeys(); render(); },
  testKey() { actions.saveKeys(); return busy("연결 확인 중", async () => { const out = await llm().json("숫자 1을 ok 칸에 넣어 JSON으로 답하라.", { type: "object", properties: { ok: { type: "integer" } }, required: ["ok"] }, null, 50); alert(`연결됨: ${JSON.stringify(out)}`); }); },
  saveName() { S.name = $("#name").value.trim(); S.mode = $("#mode").value; ui.cur = 0; save(); render(); },
  answer(el) {
    const qid = trainQids()[ui.cur];
    S.answers[qid] = el.dataset.l; S.answerLog[qid] = { t: now(), source: "survey" }; save();
    if (ui.cur < trainQids().length - 1) ui.cur++;
    render();
  },
  prev() { ui.cur = Math.max(0, ui.cur - 1); render(); },
  next() { ui.cur = Math.min(trainQids().length - 1, ui.cur + 1); render(); },
  nextEmpty() { const qs = trainQids(), i = qs.findIndex((q, k) => k > ui.cur && !S.answers[q]), j = i >= 0 ? i : qs.findIndex((q) => !S.answers[q]); if (j >= 0) ui.cur = j; render(); },
  project() { reproject(); save(); render(); },
  writeProfile() {
    if (S.profile?.claims && S.profile.changelog?.length && !confirm("다시 쓰면 피드백으로 고친 주장이 사라집니다. 계속할까요?")) return;
    return busy("LLM이 프로필을 쓰는 중", async () => {
      reproject();
      const L = llm(), { claims, attempts } = await writeProfile(L, S.profile.graph);
      Object.assign(S.profile, { claims, claims_at: now(), claims_n_answers: Object.keys(S.answers).length, model: L.model, attempts, changelog: [] });
      save();
    });
  },
  ask() { const t = $("#ask").value; return busy("클론이 생각하는 중", () => ask(t)); },
  askRandom() {
    const left = G.qs.map((q) => q.qid).filter((q) => !S.answers[q] && (S.eval.done || !isEvalQ(q)));
    if (!left.length) { ui.err = "모든 문항에 답했습니다."; return render(); }
    return busy("클론이 생각하는 중", () => ask(left[Math.floor(Math.random() * left.length)]));
  },
  fbOk(el) { const m = ui.chat[+el.dataset.i]; return feedback(m, m.pick, "", +el.dataset.i); },
  fbWrong(el) { const i = +el.dataset.i, m = ui.chat[i]; return feedback(m, $(`#fbActual${i}`).value, $(`#fbReason${i}`).value.trim(), i); },
  lockR1() { return busy("1차 예측을 잠그는 중", () => lockRound("r1")); },
  lockR2() { return busy("2차 예측을 잠그는 중", () => lockRound("r2")); },
  applyEvalFb() { document.querySelectorAll("[data-reason]").forEach((x) => { S.eval.e1[x.dataset.reason].reason = x.value.trim(); }); return busy("피드백을 반영하는 중", applyEvalFeedback); },
  evalAnswer(el) {
    const { part, q, l } = el.dataset;
    document.querySelectorAll("[data-reason]").forEach((x) => { S.eval.e1[x.dataset.reason].reason = x.value.trim(); });
    S.eval[part][q] = { choice: l, t: now(), reason: "" };
    if (part === "e2" && SETS.eval_E2.every((x) => S.eval.e2[x])) {
      S.eval.done = true; S.eval.done_at = now();
      for (const x of SETS.eval_E2) { S.answers[x] = S.eval.e2[x].choice; S.answerLog[x] = { t: now(), source: "eval-E2" }; }
    }
    save(); render();
  },
  resetEval() { if (confirm("평가 기록을 지울까요? (같은 문항으로 다시 하면 더는 블라인드가 아닙니다)")) { S.eval = blankEval(); save(); render(); } },
  export: exportJson,
  async sample(el) {
    if (Object.keys(S.answers).length && !confirm("지금 데이터를 덮어씁니다. 계속할까요?")) return;
    const o = await (await fetch(`data/sample_${el.dataset.n}.json`)).json();
    ui.chat = []; alert(importObj(o, "시연용 가상 페르소나: ")); render();
  },
  resetAll() { if (confirm("답·프로필·피드백·평가를 모두 지울까요?")) { S = blank(); ui.chat = []; save(); render(); } },
};

function feedback(m, actual, reason, i) {
  return busy("피드백을 반영하는 중", async () => {
    const fb = addFeedbackRecord(m.qid, m.pick, actual, reason, "chat");
    const log = await updateClaims([fb], $(`#fbLlm${i}`)?.checked);
    m.fbDone = `${fb.id} ${fb.verdict === "correct" ? "맞음" : `틀림 → 실제 ${actual}`}, 바뀐 주장 ${log.length}개`;
    save();
  });
}

document.addEventListener("click", (e) => {
  const t = e.target.closest("[data-tab]");
  if (t) { ui.tab = t.dataset.tab; ui.err = ""; render(); return; }
  const a = e.target.closest("[data-act]");
  if (a && actions[a.dataset.act] && !ui.busy) actions[a.dataset.act](a);
});
document.addEventListener("keydown", (e) => { if (e.key === "Enter" && e.target.id === "ask" && !ui.busy) actions.ask(); });
document.addEventListener("change", async (e) => {
  if (e.target.id !== "importFile" || !e.target.files[0]) return;
  try { alert(importObj(JSON.parse(await e.target.files[0].text()))); ui.chat = []; } catch (err) { ui.err = String(err.message || err); }
  render();
});

async function init() {
  const [qs, gj, sets] = await Promise.all(["questions", "graph", "sets"].map((f) => fetch(`data/${f}.json`).then((r) => r.json())));
  G = makeGraph(gj, qs); SETS = sets; bigram = makeBigramIndex(qs);
  try {
    const e = await fetch("data/q_emb.json");
    if (e.ok) { const j = await e.json(); const b = atob(j.vectors), buf = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) buf[i] = b.charCodeAt(i); QEMB = { ...j, vectors: new Float32Array(buf.buffer) }; }
  } catch (err) { console.warn("q_emb.json 없음: 글자 2-gram으로 검색", err); }
  ui.tab = Object.keys(S.answers).length ? "survey" : "settings";
  render();
}
init();
