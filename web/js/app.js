// 디지털 클론: 채팅이 첫 화면인 정적 웹앱. 상태는 localStorage에만 저장한다 (키는 따로, 내보내기에 넣지 않음).
// 화면: chat(홈) / train(클론 키우기: 문항 응답) / profile / eval(블라인드 평가) / settings(키·데이터)
import { LETTERS, isLetter, makeGraph, predict, buildProfile, contributions, chosenNodes, evidenceForQuestion, item, nodeOf } from "./graph.js";
import { LLM, DEFAULTS, embedQuery } from "./llm.js";
import { writeProfile, renderProfileMd, llmPicks, cloneAnswer, applyFeedback, makeBigramIndex, embSims, textSim, KINDS } from "./clone.js";

const APP_VERSION = "web-2";
const SKEY = "dc_state_v1", KKEY = "dc_keys_v1";
const MIN_TRAIN = 50, MIN_CHAT = 10, CHAT_KEEP = 100;
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const now = () => new Date().toISOString();
const today = () => new Date().toISOString().slice(0, 10);

// 직접 그린 캐릭터 (둥근 반죽 + 새싹). 외부 캐릭터를 본뜨지 않았다.
const MASCOT = `<svg viewBox="0 0 120 120" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
<ellipse cx="60" cy="112" rx="30" ry="5" fill="#000" opacity=".07"/>
<path d="M60 26c4-12 16-16 24-12-2 10-12 15-22 14z" fill="#7cc36a"/><path d="M60 28c-4-10-14-13-21-9 2 8 11 12 20 11z" fill="#93d37e"/>
<path d="M60 24v10" stroke="#5aa34a" stroke-width="3" stroke-linecap="round"/>
<path d="M22 72c0-24 17-40 38-40s38 16 38 40-15 36-38 36-38-12-38-36z" fill="#fff6ea" stroke="#f1d3ae" stroke-width="2"/>
<ellipse cx="40" cy="80" rx="8" ry="5" fill="#ffb98a" opacity=".7"/><ellipse cx="80" cy="80" rx="8" ry="5" fill="#ffb98a" opacity=".7"/>
<circle cx="46" cy="69" r="4.5" fill="#3a2a1e"/><circle cx="74" cy="69" r="4.5" fill="#3a2a1e"/>
<circle cx="47.5" cy="67.5" r="1.5" fill="#fff"/><circle cx="75.5" cy="67.5" r="1.5" fill="#fff"/>
<path d="M54 80q6 6 12 0" stroke="#3a2a1e" stroke-width="3" fill="none" stroke-linecap="round"/></svg>`;

// ---------- 상태 ----------
const blankEval = () => ({ r1: null, e1: {}, fb: null, r2: null, e2: {}, done: false });
const blank = () => ({ kind: "digital-clone-state", version: 1, name: "", mode: "short", answers: {}, answerLog: {},
  profile: null, feedback: [], notes: [], eval: blankEval(), usage: { calls: 0, input: 0, output: 0, byDay: {} }, errors: [], chat: [], created_at: now() });
let S = Object.assign(blank(), JSON.parse(localStorage.getItem(SKEY) || "{}"));
// 답변 생성은 Groq만 쓴다: Gemini 생성 모델 무료 한도(모델당 하루 약 20회)로는 깨우기·대화·평가 한 바퀴를 못 돈다.
// Gemini 키는 새 질문 검색(임베딩, 한도가 따로 넉넉함)에만 쓰고, 없거나 한도·오류면 글자 비교로 넘어간다.
let K = Object.assign({ groqKey: "", groqModel: "", geminiKey: "" }, JSON.parse(localStorage.getItem(KKEY) || "{}"), { backend: "groq" });
const save = () => { S.chat = (S.chat || []).slice(-CHAT_KEEP); localStorage.setItem(SKEY, JSON.stringify(S)); };
const saveKeys = () => localStorage.setItem(KKEY, JSON.stringify(K));
const ui = { view: "landing", cur: 0, busy: "", err: "", info: "", menu: false, draft: "", pop: "", trainDone: false };

let G, SETS, QEMB = null, bigram;
const evalQids = () => [...SETS.eval_E1, ...SETS.eval_E2];
const isEvalQ = (q) => SETS.eval_E1.includes(q) || SETS.eval_E2.includes(q);
const Q = (qid) => G.qs[G.qIndex[qid]];
const optText = (qid, l) => Q(qid).opts[LETTERS.indexOf(l)];
const trainQids = () => (S.mode === "short" ? SETS.short : G.qs.map((q) => q.qid).filter((q) => !isEvalQ(q)));
const nAnswers = () => Object.keys(S.answers).length;
const nTrainDone = () => trainQids().filter((q) => S.answers[q]).length;
const hasKey = () => !!K.groqKey;
const cloneName = () => (S.name ? `${S.name}의 클론` : "나의 클론");
const qTitle = (qid) => Q(qid).title || Q(qid).q.slice(0, 30);
const qchip = (qid) => /^q\d{3}$/.test(qid)
  ? `<span class="qchip" data-act="pop" data-q="${qid}">${esc(qTitle(qid))}</span>` : `<span class="qchip">피드백 ${esc(qid)}</span>`;

function llm() {
  return new LLM(K, (u) => {
    const d = (S.usage.byDay[today()] ||= {});
    d[u.model] = (d[u.model] || 0) + 1;
    S.usage.calls++; S.usage.input += u.input; S.usage.output += u.output;
    save();
  });
}

async function busy(label, fn) {
  ui.busy = label; ui.err = ""; render();
  try { await fn(); } catch (e) {
    console.error(e); ui.err = String(e.message || e);
    // 실패도 기록해 내보내기에 남긴다 (어느 단계에서 멈췄는지 나중에 알 수 있게). 키는 오류 문구에 들어가지 않는다.
    (S.errors ||= []).push({ t: now(), tab: ui.view, action: label, backend: K.backend, message: ui.err.slice(0, 500) });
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

// ---------- 공통 화면 조각 ----------
function render() {
  const view = { landing: vLanding, chat: vChat, train: vTrain, profile: vProfile, eval: vEval, settings: vSettings }[ui.view];
  $("#app").className = ui.view === "landing" ? "is-landing" : "";
  $("#app").innerHTML = view() + (ui.menu ? vMenu() : "")
    + (ui.err ? `<div class="toast"><button data-act="closeToast">✕</button>${esc(ui.err)}</div>` : "")
    + (ui.info ? `<div class="toast info"><button data-act="closeToast">✕</button>${esc(ui.info)}</div>` : "")
    + (ui.pop ? `<div class="pop" data-act="closePop">${ui.pop}</div>` : "");
  const sc = $(".scroll");
  if (sc && ui.view === "chat") sc.scrollTop = sc.scrollHeight;
  const ta = $("#ask");
  if (ta) { ta.value = ui.draft; autosize(ta); }
}
const autosize = (ta) => { ta.style.height = "auto"; ta.style.height = Math.min(ta.scrollHeight, 120) + "px"; };

const topBar = (title, sub = "") => `<div class="top"><button class="icon-btn" data-act="go" data-v="chat" aria-label="뒤로">‹</button>
  <h1>${title}${sub ? `<div class="sub">${sub}</div>` : ""}</h1></div>`;

function growBar() {
  const total = trainQids().length, n = nTrainDone();
  const marks = [[MIN_CHAT, "대화 시작"], [MIN_TRAIN, "클론 깨우기"], ...(total > MIN_TRAIN ? [[total, "다 답함"]] : [])].filter(([m]) => m <= total);
  const pct = (x) => (100 * x) / total;
  return `<div class="grow"><div class="grow-bar"><div class="fill" style="width:${pct(n)}%"></div>
    ${marks.map(([m]) => `<div class="dot ${n >= m ? "on" : ""}" style="left:${pct(m)}%"></div>`).join("")}</div>
    <div class="grow-labels">${marks.map(([m, l]) => `<span class="${n >= m ? "on" : ""}" style="left:${pct(m)}%">${l}</span>`).join("")}</div></div>`;
}

function level() {
  const n = nTrainDone();
  if (n < MIN_CHAT) return `아직 너에 대해 아는 게 없어 · 질문 ${n}개`;
  if (n < MIN_TRAIN) return `조금씩 알아 가는 중 · 질문 ${n}개`;
  if (!S.profile?.claims) return `깨울 준비 완료 · 질문 ${n}개`;
  return `너처럼 생각하는 중 · 질문 ${nAnswers()}개 · 피드백 ${S.feedback.length}개`;
}

// ---------- 랜딩 ----------
// 사이트에 들어오면 먼저 보이는 소개 화면. 시작하면 채팅으로 간다(새로고침하면 다시 보인다).
function vLanding() {
  const back = nAnswers() > 0;
  const step = (n, t, d) => `<div class="l-step"><div class="l-n">${n}</div><div><b>${t}</b><p>${d}</p></div></div>`;
  return `<div class="landing">
  <header class="l-nav"><div class="l-brand"><span class="avatar">${MASCOT}</span>디지털 클론</div>
    <button class="btn small" data-act="go" data-v="chat">${back ? "이어서 대화하기" : "시작하기"}</button></header>
  <section class="l-hero">
    <div class="l-copy">
      <div class="tag">질문 50개로 만드는 나의 AI 분신</div>
      <h1>나처럼 생각하는<br><em>디지털 클론</em>과 대화해 보세요</h1>
      <p>일상 속 선택 질문에 답하면, 클론이 내 답들 사이의 연결을 읽고 처음 보는 질문에도 "나라면 이렇게 할 거야" 하고 답해요. 왜 그렇게 생각했는지 근거도 함께 보여 줘요.</p>
      <div class="row"><button class="btn primary l-cta" data-act="go" data-v="chat">${back ? `${esc(cloneName())}에게 가기` : "내 클론 만들기"}</button>
        ${back ? "" : `<button class="btn l-cta" data-act="sample" data-n="김도윤">가상 인물로 둘러보기</button>`}</div>
    </div>
    <div class="l-visual">
      <div class="l-ex">대화 예시</div>
      <div class="l-mascot">${MASCOT}</div>
      <div class="l-bubble u">회식 2차 가자고 하면 갈 거야?</div>
      <div class="l-bubble c">나라면 한 시간만 있다가 먼저 일어날 것 같아. 다음 날 일정을 더 챙기는 편이거든.</div>
    </div>
  </section>
  <section class="l-steps">
    ${step(1, "질문에 답하기", "일상 속 선택 질문 50개에 네 개 중 하나를 골라요. 5분이면 충분해요.")}
    ${step(2, "클론 깨우기", "내 답들 사이의 연결로 판단 성향을 정리한 프로필이 만들어져요.")}
    ${step(3, "대화하고 가르치기", "아무 질문이나 물어보고, 틀리면 \"아니야, 나라면…\"으로 바로잡아 줘요.")}
  </section>
  <footer class="l-foot">답과 API 키는 이 브라우저에만 저장되고 서버로 보내지 않아요. 답을 쓰는 데는 각자의 무료 Groq 키(답변)와 Gemini 키(새 질문 검색)를 써요.</footer>
</div>`;
}

// ---------- 채팅 ----------
function vChat() {
  return `<div class="top"><div class="avatar">${MASCOT}</div><h1>${esc(cloneName())}<div class="sub">${esc(level())}</div></h1>
    <button class="icon-btn" data-act="menu" aria-label="메뉴">☰</button></div>
  <div class="scroll">
    <div class="hero"><div class="hero-avatar">${MASCOT}</div><div class="name">${esc(cloneName())}</div><div class="level">${esc(level())}</div>
      ${growBar()}
      ${nTrainDone() < trainQids().length ? `<button class="btn primary" data-act="go" data-v="train">🌱 질문 답하고 클론 키우기</button>` : ""}</div>
    ${greeting()}
    ${(S.chat || []).map(msgHtml).join("")}
    ${ui.busy && ui.view === "chat" ? `<div class="msg clone"><div class="avatar">${MASCOT}</div><div class="bubble typing"><i></i><i></i><i></i></div></div><div class="busy-label">${esc(ui.busy)}</div>` : ""}
  </div>
  <div class="composer"><button class="dice" data-act="askRandom" title="아직 안 답한 질문 하나를 클론에게 물어보기">🎲</button>
    <textarea id="ask" rows="1" placeholder="클론에게 물어보기"></textarea>
    <button class="send" data-act="ask" aria-label="보내기" ${ui.busy ? "disabled" : ""}>↑</button></div>`;
}

function cloneBubble(inner) { return `<div class="msg clone"><div class="avatar">${MASCOT}</div><div class="bubble">${inner}</div></div>`; }

function greeting() {
  const n = nTrainDone();
  let text, chips = "";
  if (n < MIN_CHAT) {
    text = `안녕! 나는 ${S.name ? `${esc(S.name)}의` : "너의"} 디지털 클론이야. 지금은 너에 대해 아는 게 거의 없어.\n질문에 답해 주면 너라면 어떻게 고를지 배워 둘게. ${MIN_CHAT}개부터 대화할 수 있고, ${MIN_TRAIN}개가 모이면 나를 깨울 수 있어.`;
    chips = `<button class="chip-btn" data-act="go" data-v="train">🌱 질문 답하러 가기</button><button class="chip-btn" data-act="go" data-v="settings">🔑 키·이름 설정</button>`;
  } else if (!S.profile?.claims) {
    text = n >= MIN_TRAIN
      ? `질문 ${n}개가 모였어! 이제 나를 깨워 줘. 네 답을 묶어서 "나는 이런 사람" 프로필을 만들면 더 너처럼 말할 수 있어.`
      : `질문 ${n}개를 봤어. 이미 있는 질문은 물어봐도 돼. ${MIN_TRAIN}개가 모이면 나를 깨워서 더 너처럼 말할게.`;
    chips = (n >= MIN_TRAIN ? `<button class="chip-btn" data-act="wake">✨ 클론 깨우기 ${hasKey() ? "" : "(키 필요)"}</button>` : `<button class="chip-btn" data-act="go" data-v="train">🌱 더 답하기</button>`)
      + `<button class="chip-btn" data-act="askRandom">🎲 아직 안 답한 질문 물어보기</button>`;
  } else {
    text = `나 깨어 있어! 고민되는 상황을 말해 주면 너라면 어떻게 할지 답해 볼게. 내 답이 틀리면 알려 줘. 그만큼 더 닮아 갈게.`;
    chips = ["친구가 큰돈을 빌려 달라고 하면?", "주말 약속이 갑자기 취소되면 뭐 해?", "팀플에서 무임승차하는 사람이 있으면?"]
      .map((t) => `<button class="chip-btn" data-act="suggest" data-t="${esc(t)}">${esc(t)}</button>`).join("") + `<button class="chip-btn" data-act="askRandom">🎲 랜덤 질문</button>`;
  }
  if (!hasKey() && n >= MIN_CHAT) chips += `<button class="chip-btn" data-act="go" data-v="settings">🔑 LLM 키 넣기</button>`;
  return cloneBubble(`<p>${text}</p><div class="chips">${chips}</div>`);
}

function msgHtml(m, i) {
  if (m.role === "user") return `<div class="msg user"><div class="bubble">${esc(m.text)}</div></div>`;
  if (m.kind === "note") return cloneBubble(`<p>${esc(m.text)}</p>${m.chips ? `<div class="chips">${m.chips.map(([act, v, label]) => `<button class="chip-btn" data-act="${act}" data-v="${v}">${esc(label)}</button>`).join("")}</div>` : ""}`);
  const a = m.answer;
  let inner = "";
  if (m.kind === "mc") {
    const q = Q(m.qid);
    inner += `<div class="qcard"><div class="t">${esc(q.q)}</div>${q.opts.map((t, k) => `<div class="o ${LETTERS[k] === m.pick ? "pick" : ""}"><b>${LETTERS[k]}</b>${esc(t)}</div>`).join("")}</div>`;
    inner += `<p>${a ? esc(a.answer) : m.pick ? `나라면 ${m.pick}번, "${esc(optText(m.qid, m.pick))}" 쪽을 고를 것 같아.` : "이건 아직 판단할 근거가 부족해. 비슷한 질문에 더 답해 주면 알 수 있을 것 같아."}</p>`;
    if (!a && m.pick && !hasKey()) inner += `<div class="meta">LLM 키를 넣으면 이유까지 말로 설명해 줄게.</div>`;
  } else {
    inner += `<p>${a ? esc(a.answer) : "이 질문과 비슷한 질문에서 너는 이렇게 골랐어. 키를 넣고 나를 깨우면 이걸로 직접 답해 줄게."}</p>`;
  }
  if (a?.follow_up) inner += `<div class="follow">🤔 ${esc(a.follow_up)}</div>`;
  inner += `<div class="meta">${m.kind === "mc" ? `확신 ${esc(m.confidence)} · 내 답 ${m.nChosen}개를 근거로 봤어` : `가까운 질문 찾기: ${esc(m.how)}`}</div>`;
  inner += whyHtml(m);
  if (m.kind === "mc" && m.pick) inner += fbHtml(m, i);
  if (m.kind === "free" && a) inner += fbFreeHtml(m, i) + nearHtml(m, i);
  return cloneBubble(inner);
}

function whyHtml(m) {
  const a = m.answer, rows = [];
  if (a?.evidence?.length) rows.push(...a.evidence.map((e) => `<div class="ev"><span class="w pos">근거</span><span>${qchip(e.qid)} ${esc(e.why)}</span></div>`));
  if (a?.counterevidence?.length) rows.push(...a.counterevidence.map((e) => `<div class="ev"><span class="w neg">반대</span><span>${qchip(e.qid)} ${esc(e.why)}</span></div>`));
  let graph = "";
  if (m.kind === "mc") {
    const mx = Math.max(...m.scores), mn = Math.min(...m.scores), span = mx - mn || 1;
    graph = `<h3 class="small" style="margin:10px 0 4px">선택지별 점수 (그래프)</h3>` + [0, 1, 2, 3].map((k) => `<div class="sbar"><b>${LETTERS[k]}</b><div class="track"><div style="width:${8 + 92 * (m.scores[k] - mn) / span}%"></div></div><span>${m.scores[k] >= 0 ? "+" : ""}${m.scores[k].toFixed(1)}</span></div>`).join("")
      + (m.contrib?.length ? `<h3 class="small" style="margin:10px 0 4px">이 선택을 밀어 주거나 깎은 내 답</h3>` + m.contrib.map((c) => `<div class="ev"><span class="w ${c.w >= 0 ? "pos" : "neg"}">${c.w >= 0 ? "+" : ""}${c.w.toFixed(2)}</span><span>${qchip(c.qid)} <span class="q">→ ${esc(optText(c.qid, c.l))}</span></span></div>`).join("") : "");
  } else if (m.near?.length) {
    graph = `<h3 class="small" style="margin:10px 0 4px">가까운 질문과 내 답</h3>` + m.near.map(([s, q]) => `<div class="ev"><span class="w">${s.toFixed(2)}</span><span>${qchip(q)} <span class="q">→ ${S.answers[q] ? esc(optText(q, S.answers[q])) : "아직 안 답함"}</span></span></div>`).join("");
  }
  const n = (a?.evidence?.length || 0) + (a?.counterevidence?.length || 0);
  return `<details class="why"><summary>왜 그렇게 생각했냐면${n ? ` · 근거 ${n}개` : ""}</summary>${rows.join("")}${graph}</details>`;
}

function fbHtml(m, i) {
  if (m.fbDone) return `<div class="done-note">✓ ${esc(m.fbDone)}</div>`;
  if (!m.fbOpen) return `<div class="fb"><button class="btn small soft" data-act="fbOk" data-i="${i}">👍 맞아, 나도 그래</button><button class="btn small" data-act="fbOpen" data-i="${i}">아니야, 나라면…</button></div>`;
  return `<div class="fb">${[...LETTERS].map((l) => `<button class="opt-pill ${m.fbSel === l ? "sel" : ""}" data-act="fbSel" data-i="${i}" data-l="${l}">${l}. ${esc(optText(m.qid, l))}</button>`).join("")}
    <input type="text" id="fbReason${i}" placeholder="왜 그걸 고르는지 한 줄 (선택)"><button class="btn small primary" data-act="fbSend" data-i="${i}" ${m.fbSel ? "" : "disabled"}>알려 주기</button></div>`;
}

function vMenu() {
  const item = (v, ic, t, s) => `<button class="item" data-act="go" data-v="${v}"><span class="ic">${ic}</span><span>${t}<small>${s}</small></span></button>`;
  return `<div class="sheet-bg" data-act="menu"></div><div class="sheet"><div class="grab"></div>
    ${item("train", "🌱", "클론 키우기", `질문에 답하기 · ${nTrainDone()}/${trainQids().length}`)}
    ${item("profile", "🪞", "내 클론 프로필", S.profile?.claims ? `주장 ${S.profile.claims.length}개 · 근거 질문 포함` : "아직 깨우기 전")}
    ${item("eval", "🧪", "블라인드 평가", S.eval.done ? "완료 · 결과 보기" : S.eval.r1 ? "진행 중" : "클론이 나를 얼마나 맞히는지 시험")}
    ${item("settings", "⚙️", "설정·데이터", "LLM 키, 이름, 내보내기·가져오기")}
    <button class="item" data-act="clearChat"><span class="ic">🧹</span><span>대화 지우기<small>답과 프로필은 그대로</small></span></button></div>`;
}

// ---------- 클론 키우기 (문항 응답) ----------
function vTrain() {
  const qids = trainQids(), n = nTrainDone();
  if (ui.trainDone) {
    return topBar("클론 키우기") + `<div class="page"><div class="card" style="text-align:center"><div class="hero-avatar">${MASCOT}</div>
      <h2>${n >= MIN_TRAIN ? "이제 나를 깨울 수 있어!" : "고마워! 조금 더 알게 됐어"}</h2><p class="muted">지금까지 질문 ${n}개에 답했어.</p>
      <div class="row" style="justify-content:center">${n < qids.length ? `<button class="btn" data-act="trainMore">계속 답하기</button>` : ""}<button class="btn primary" data-act="go" data-v="chat">클론에게 가기</button></div></div></div>`;
  }
  ui.cur = Math.min(ui.cur, qids.length - 1);
  const qid = qids[ui.cur], q = Q(qid), a = S.answers[qid];
  return topBar("클론 키우기", `${S.mode === "short" ? "짧은 모드" : "전체"} · ${n}/${qids.length}`) + `<div class="page">
    ${growBar()}
    <div class="between"><span class="tag">${esc(q.cat)}</span><span class="small muted">${ui.cur + 1}번째 질문</span></div>
    ${q.title ? `<div class="small muted" style="margin-top:12px">${esc(q.title)}</div>` : ""}<div class="qbig">${esc(q.q)}</div>
    ${q.opts.map((t, i) => `<button class="opt ${a === LETTERS[i] ? "sel" : ""}" data-act="answer" data-l="${LETTERS[i]}">${esc(t)}</button>`).join("")}
    <div class="between" style="margin-top:8px"><button class="btn small" data-act="prev" ${ui.cur ? "" : "disabled"}>‹ 이전</button>
      <button class="btn small" data-act="nextEmpty">안 답한 질문으로 ›</button></div>
    <p class="small muted" style="text-align:center;margin-top:18px">정답은 없어요. 실제로 그 상황이라면 할 법한 쪽을 골라 주세요. 고르면 바로 저장돼요.</p></div>`;
}

// ---------- 프로필 ----------
function vProfile() {
  const n = nAnswers(), p = S.profile;
  let h = topBar("내 클론 프로필", p?.claims ? `${esc(p.model || "")} · 답 ${p.claims_n_answers}개로 작성` : "") + `<div class="page">`;
  if (!p?.claims) {
    h += `<div class="card" style="text-align:center"><div class="hero-avatar">${MASCOT}</div><h2>아직 깨우기 전이에요</h2>
      <p class="muted small">질문 ${MIN_TRAIN}개 이상 답하면, 내 답끼리 함께 고르는 묶음을 그래프로 찾고 LLM이 "나는 이런 사람" 문장으로 정리해요. 모든 문장에 근거 질문이 붙어요.</p>
      <button class="btn primary" data-act="wake" ${n < MIN_TRAIN ? "disabled" : ""}>✨ 클론 깨우기 (LLM 1회)</button>${n < MIN_TRAIN ? `<p class="small muted">지금 ${n}개 · ${MIN_TRAIN - n}개 더 필요해요</p>` : ""}</div>`;
  } else {
    for (const [kind, title] of Object.entries(KINDS)) {
      const cs = p.claims.filter((c) => c.kind === kind);
      if (!cs.length) continue;
      h += `<div class="card"><h2>${{ summary: "🧭", principle: "📌", condition: "🔀", unconfirmed: "❔" }[kind]} ${title}</h2>${cs.map((c) => `<div class="claim">${esc(c.text)}${c.note ? ` <span class="tag">${esc(c.note)}</span>` : ""}
        <div class="cite">근거 ${c.evidence_ids.map(qchip).join("")}${c.counter_ids.length ? `<br>반례 ${c.counter_ids.map(qchip).join("")}` : ""}</div></div>`).join("")}</div>`;
    }
    if (p.changelog?.length) h += `<details class="card"><summary><b>피드백으로 바뀐 기록 (${p.changelog.length})</b></summary>${p.changelog.map((r) => `<div class="claim small">${r.claim == null ? esc(r.change) : `주장 ${r.claim + 1}: ${esc(r.change)}${r.before !== r.after ? `<div class="cite">전: ${esc(r.before)}<br>후: ${esc(r.after)}</div>` : ""}`}</div>`).join("")}</details>`;
    const stale = p.claims_n_answers !== n;
    h += `<div class="card small"><div class="between"><span class="muted">${stale ? `프로필을 쓴 뒤 답이 바뀌었어요 (${p.claims_n_answers} → ${n})` : "답이 많이 늘면 다시 써 보세요"}</span>
      <button class="btn small" data-act="wake">다시 쓰기</button></div></div>`;
  }
  if (p?.graph) {
    const gp = p.graph;
    h += `<details class="card"><summary><b>그래프가 찾은 묶음 보기</b> <span class="small muted">성향 ${gp.tendencies.length} · 긴장 ${gp.tensions.length} · 미확인 ${gp.unconfirmed.reduce((s, u) => s + u.count, 0)}</span></summary>
      ${gp.tendencies.map((t) => `<h3>${t.id} · 선택 ${t.size}개 · ${esc(Object.keys(t.categories).join(", "))}</h3>${t.evidence.map((e) => `<div class="ev small"><span>${qchip(e.qid)} <span class="q">→ ${esc(e.chosen)}</span></span></div>`).join("")}`).join("")}
      <h3>긴장 (반대로 판단되는 선택 쌍)</h3>${gp.tensions.map((c) => `<div class="ev small"><span>${qchip(c.a.qid)} ${esc(c.a.chosen)} ↔ ${qchip(c.b.qid)} ${esc(c.b.chosen)}</span></div>`).join("")}</details>`;
  }
  return h + `</div>`;
}

// ---------- 블라인드 평가 ----------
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
  let h = topBar("블라인드 평가", `${evalQids().length}문항 · 클론이 먼저 예측을 잠가요`) + `<div class="page"><div class="card small">
    <p style="margin-top:0">학습에 쓰지 않은 ${evalQids().length}문항(E1 ${SETS.eval_E1.length} + E2 ${SETS.eval_E2.length})으로 클론을 시험해요. 클론이 <b>먼저 예측을 잠근 뒤</b> 내가 답하고, 나중에 비교해요. E1 답은 피드백으로 클론에 들어가고, E2로 피드백 전후를 비교해요.</p>
    ${step(1, nTrain >= MIN_TRAIN, `질문 ${MIN_TRAIN}개 이상 답하기 (지금 ${nTrain}개)`)}
    ${step(2, !!S.profile?.claims, "클론 깨우기 (프로필 쓰기)")}
    ${step(3, !!E.r1, `1차 예측 잠그기: ${evalQids().length}문항`)}
    ${step(4, E.r1 && SETS.eval_E1.every((q) => E.e1[q]), `E1 ${SETS.eval_E1.length}문항 답하기`)}
    ${step(5, !!E.fb, "E1 답을 피드백으로 반영")}
    ${step(6, !!E.r2, `2차 예측 잠그기: E2 ${SETS.eval_E2.length}문항`)}
    ${step(7, E.done, `E2 ${SETS.eval_E2.length}문항 답하기 → 결과`)}</div>`;
  const btn = (act, label) => `<button class="btn primary block" data-act="${act}" ${ui.busy ? "disabled" : ""}>${ui.busy ? esc(ui.busy) + "…" : label}</button>`;
  if (!ready) return h + `<p class="muted small" style="text-align:center">1·2단계를 먼저 끝내 주세요.</p></div>`;
  if (!E.r1) return h + btn("lockR1", `1차 예측 잠그기 (LLM 약 10회)`) + `</div>`;
  const e1Left = SETS.eval_E1.filter((q) => !E.e1[q]);
  if (e1Left.length) return h + evalQuestion(e1Left[0], "e1", SETS.eval_E1.length - e1Left.length, SETS.eval_E1.length) + `</div>`;
  if (!E.fb) return h + evalReview(SETS.eval_E1) + btn("applyEvalFb", "E1 피드백 반영 (LLM 1회)") + `</div>`;
  if (!E.r2) return h + btn("lockR2", `2차 예측 잠그기 (LLM 약 5회)`) + `</div>`;
  const e2Left = SETS.eval_E2.filter((q) => !E.e2[q]);
  if (e2Left.length) return h + evalQuestion(e2Left[0], "e2", SETS.eval_E2.length - e2Left.length, SETS.eval_E2.length) + `</div>`;
  const rows = evalQids().map((q) => {
    const ans = (E.e1[q] || E.e2[q])?.choice, r1 = E.r1?.preds[q], r2 = E.r2?.preds[q];
    const cell = (l) => !l ? "–" : `<span class="${l === ans ? "ok" : "bad"}">${l}</span>`;
    return `<tr><td>${q}</td><td>${ans || "–"}</td><td>${cell(r1?.graph.pick)}</td><td>${cell(r1?.llm.first)}</td><td>${r2 ? cell(r2.graph.pick) : ""}</td><td>${r2 ? cell(r2.llm.first) : ""}</td></tr>`;
  }).join("");
  return h + `<div class="card"><h2>결과</h2><table><tr><th>조건</th><th>n</th><th>top-1</th><th>top-2</th></tr>
    ${evalSummary(E).map(([name, r]) => `<tr><td>${name}</td><td>${r?.n ?? "–"}</td><td>${r ? r.top1.toFixed(2) : "–"}</td><td>${r ? r.top2.toFixed(2) : "–"}</td></tr>`).join("")}</table>
    <p class="small muted">무작위로 고르면 top-1 0.25, top-2 0.50. 한 사람당 20~40문항이라 몇 문항 차이는 우연일 수 있어요.</p>
    <div class="row"><button class="btn primary" data-act="export">결과 내보내기 (JSON)</button><button class="btn" data-act="resetEval">평가 초기화</button></div></div>
    <details class="card"><summary><b>문항별</b></summary><table><tr><th>문항</th><th>내 답</th><th>그래프 1차</th><th>LLM 1차</th><th>그래프 2차</th><th>LLM 2차</th></tr>${rows}</table></details></div>`;
}

function evalQuestion(qid, part, done, total) {
  const q = Q(qid);
  return `<div class="between"><span class="tag">${part.toUpperCase()} ${done + 1}/${total}</span><span class="small muted">🔒 클론 예측은 이미 잠겨 있어요</span></div>
    <div class="qbig">${esc(q.q)}</div>
    ${q.opts.map((t, i) => `<button class="opt" data-act="evalAnswer" data-part="${part}" data-q="${qid}" data-l="${LETTERS[i]}">${esc(t)}</button>`).join("")}
    ${part === "e1" && done ? evalReview(SETS.eval_E1.filter((q2) => S.eval.e1[q2]).slice(-1)) : ""}`;
}

function evalReview(qids) {
  return qids.map((q) => {
    const a = S.eval.e1[q], p = S.eval.r1.preds[q];
    return `<div class="card small"><b>${esc(qTitle(q))}</b><br>내 답: ${esc(optText(q, a.choice))}<br>클론: 그래프 ${p.graph.pick ? esc(optText(q, p.graph.pick)) : "근거 부족"} · 프로필+LLM ${p.llm.first ? esc(optText(q, p.llm.first)) : "–"}
    ${p.graph.pick !== a.choice || p.llm.first !== a.choice ? `<input class="field" style="margin-top:8px" type="text" data-reason="${q}" value="${esc(a.reason || "")}" placeholder="클론과 다르게 고른 이유 (선택, 피드백으로 쓰여요)">` : `<div class="ok">둘 다 맞혔어요</div>`}</div>`;
  }).join("");
}

// ---------- 설정·데이터 ----------
function vSettings() {
  const d = S.usage.byDay[today()] || {};
  return topBar("설정·데이터") + `<div class="page">
  <div class="card"><h2>🔑 LLM 키</h2>
  <p class="small muted" style="margin-top:0">둘 다 무료예요. 키는 이 브라우저에만 저장되고 내보내기 파일에도 안 들어가요.<br>· Groq: 클론의 답변, 프로필, 평가를 모두 맡아요(필수). 무료 한도는 분당 약 8,000토큰이라 몰아서 쓰면 잠깐 기다렸다 이어서 해요.<br>· Gemini: 300문항에 없는 새 질문을 했을 때 뜻이 비슷한 문항을 찾는 데만 써요(질문 1번에 1회). 키가 없거나 한도에 걸리면 글자 비교로 찾아요.</p>
  <label class="f">Groq API 키 (필수) <a class="small" href="https://console.groq.com/keys" target="_blank" rel="noopener">발급</a></label><input class="field" type="password" id="groqKey" value="${esc(K.groqKey)}" autocomplete="off">
  <label class="f">Gemini API 키 (새 질문 검색용) <a class="small" href="https://aistudio.google.com/apikey" target="_blank" rel="noopener">발급</a></label><input class="field" type="password" id="geminiKey" value="${esc(K.geminiKey)}" autocomplete="off">
  <details style="margin-top:10px"><summary class="small muted">모델 바꾸기</summary>
    <label class="f">Groq 모델</label><input class="field" type="text" id="groqModel" placeholder="${DEFAULTS.groqModel}" value="${esc(K.groqModel)}"></details>
  <div class="row" style="margin-top:14px"><button class="btn primary" data-act="saveKeys">저장</button><button class="btn" data-act="testKey">연결 확인</button><button class="btn" data-act="clearKeys">키 지우기</button></div>
  <p class="small muted">오늘 LLM 호출: ${Object.entries(d).map(([m, n]) => `${esc(m)} ${n}회`).join(", ") || "0회"}</p></div>
  <div class="card"><h2>🙂 이름과 질문 수</h2>
  <label class="f">이름 (클론 이름과 내보내기 파일에 쓰여요, 별명 가능)</label><input class="field" type="text" id="name" value="${esc(S.name)}">
  <label class="f">질문 모드</label><select class="field" id="mode"><option value="short" ${S.mode === "short" ? "selected" : ""}>짧은 모드 (${SETS.short.length}문항)</option><option value="full" ${S.mode === "full" ? "selected" : ""}>전체 (${G.qs.length - evalQids().length}문항)</option></select>
  <p class="small muted">300문항 중 ${evalQids().length}문항은 블라인드 평가용이라 클론 키우기에 나오지 않아요. 짧은 모드로 시작해 전체로 바꿔도 답은 이어져요.</p>
  <button class="btn" data-act="saveName">저장</button></div>
  <div class="card"><h2>📦 데이터</h2><p class="small muted" style="margin-top:0">내보내기 파일에는 이름, 답, 프로필, 피드백(새 질문에 적어 준 "나라면…" 포함), 평가 기록, LLM 사용량, 실패한 작업의 오류 메시지(지금 ${(S.errors || []).length}개)가 들어가요. API 키와 채팅 내용은 안 들어가요.</p>
  <div class="row"><button class="btn primary" data-act="export">내보내기 (JSON)</button><label class="btn" style="margin:0">가져오기<input type="file" id="importFile" accept=".json" hidden></label></div>
  <h3>시연용 예시</h3><p class="small muted">가상 인물의 답을 불러와요(평가 문항 답은 빼고). 지금 데이터는 덮어써요.</p>
  <div class="row"><button class="btn small" data-act="sample" data-n="김도윤">김도윤</button><button class="btn small" data-act="sample" data-n="박서연">박서연</button></div>
  <h3>초기화</h3><p class="small muted">답 ${nAnswers()}개, 피드백 ${S.feedback.length}개를 모두 지워요. 먼저 내보내기를 권해요.</p><button class="btn small" data-act="resetAll">모두 지우기</button></div>
  <p class="small muted" style="text-align:center">서버 없이 이 브라우저에만 저장돼요. LLM 요청은 브라우저에서 Groq(답변)와 Gemini(검색)로 바로 가요.</p></div>`;
}

// ---------- 동작 ----------
function exportJson() {
  const { chat, ...rest } = S; // 채팅 내용은 내보내지 않는다 (평가 분석에 필요 없음, 개인 대화)
  rest.notes = (rest.notes || []).map(({ vec, ...n }) => n); // 임베딩 벡터는 내보내지 않는다
  const out = { ...rest, kind: "digital-clone-export", app_version: APP_VERSION, exported_at: now(),
    sets: { seed: SETS.seed, eval_E1: SETS.eval_E1, eval_E2: SETS.eval_E2 }, graph_opp_t: G.oppT };
  const url = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], { type: "application/json" }));
  const a = Object.assign(document.createElement("a"), { href: url, download: `digital-clone_${S.name || "user"}_${today()}.json` });
  a.click(); URL.revokeObjectURL(url);
}

function importObj(o, msgPrefix = "") {
  if (!o || !["digital-clone-export", "digital-clone-state"].includes(o.kind) || typeof o.answers !== "object") throw new Error("디지털 클론 내보내기 파일이 아니에요.");
  const answers = {}, held = [];
  for (const [q, l] of Object.entries(o.answers)) {
    if (!(q in G.qIndex) || !isLetter(l)) continue;
    if (isEvalQ(q) && !o.eval?.done) { held.push(q); continue; } // 평가 전에는 평가 문항 답을 학습에 넣지 않는다
    answers[q] = l;
  }
  S = Object.assign(blank(), o.eval || o.profile ? o : {}, { kind: "digital-clone-state", name: o.name || "", answers, chat: [] });
  delete S.exported_at; delete S.sets; delete S.app_version; delete S.graph_opp_t;
  save();
  return `${msgPrefix}답 ${Object.keys(answers).length}개를 불러왔어요.${held.length ? ` 평가 문항 ${held.length}개 답은 학습에서 뺐어요.` : ""}`;
}

async function retrieve(text) {
  // 새 질문은 Gemini 임베딩으로 뜻이 가장 가까운 기존 문항을 찾는다. 키가 없거나 한도·오류면 글자 2-gram으로 찾는다.
  let sims = null, how = "글자 비교", qv = null;
  if (QEMB && K.geminiKey) {
    try { qv = await embedQuery(K.geminiKey, `질문: ${text}`, QEMB); sims = embSims(QEMB, qv); how = "의미 검색"; }
    catch (e) { console.warn("Gemini 임베딩 실패, 글자 비교로 찾음", e); how = /429|quota|RESOURCE_EXHAUSTED/i.test(String(e.message || e)) ? "글자 비교 (Gemini 한도)" : "글자 비교 (Gemini 오류)"; }
  }
  if (!sims) sims = bigram(text);
  const order = sims.map((s, i) => [s, G.qs[i].qid]).filter(([, q]) => S.eval.done || !isEvalQ(q)).sort((a, b) => b[0] - a[0]);
  return { order, how, qv };
}

// 새 질문 피드백: 선택지가 없어 그래프에는 못 넣는다. 맞아/아니야 + "나라면…" 한 줄을 notes에 남기고,
// 이후 채팅 답변 프롬프트에만 넣는다(블라인드 평가 예측에는 안 넣음). 대신 가까운 질문에 바로 답하면 그건 그래프에 들어간다.
function fbFreeHtml(m, i) {
  if (m.fbDone) return `<div class="done-note">✓ ${esc(m.fbDone)}</div>`;
  if (!m.fbOpen) return `<div class="fb"><button class="btn small soft" data-act="fbFreeOk" data-i="${i}">👍 맞아, 나도 그래</button><button class="btn small" data-act="fbOpen" data-i="${i}">아니야, 나라면…</button></div>`;
  return `<div class="fb"><input type="text" id="fbMine${i}" placeholder="나라면 어떻게 할지 한두 문장으로"><button class="btn small primary" data-act="fbFreeSend" data-i="${i}">알려 주기</button></div>`;
}
const nearTodo = (m) => (m.near || []).map(([, q]) => q).filter((q) => !S.answers[q] && (S.eval.done || !isEvalQ(q)));
function nearHtml(m, i) {
  const todo = nearTodo(m);
  if (m.nearQ) {
    const q = Q(m.nearQ);
    return `<div class="qcard" style="margin-top:10px"><div class="t">비슷한 질문이야. 너라면 뭘 골라?</div><div><b>${esc(q.q)}</b></div>${q.opts.map((t, k) => `<button class="opt-pill" style="display:block;width:100%;margin-top:6px" data-act="nearAns" data-i="${i}" data-l="${LETTERS[k]}">${LETTERS[k]}. ${esc(t)}</button>`).join("")}</div>`;
  }
  if (!todo.length) return m.nearDone ? `<div class="done-note">✓ ${esc(m.nearDone)}</div>` : "";
  return `${m.nearDone ? `<div class="done-note">✓ ${esc(m.nearDone)}</div>` : ""}<div class="meta">비슷한 질문 ${todo.length}개에 아직 안 답했어. 답해 주면 이런 질문을 더 잘 맞혀.</div>
    <div class="chips"><button class="chip-btn" data-act="nearOpen" data-i="${i}">✍️ 비슷한 질문 답하기</button></div>`;
}
// 고쳐 준 말은 모두 저장하고, 지금 질문과 비슷한 순으로 NOTES_K개만 프롬프트에 넣는다 (그래프에는 아무것도 더하지 않음).
// 둘 다 임베딩이 있으면 코사인(같은 Gemini 임베딩 공간), 아니면 글자 2-gram 유사도. 오래된 말도 비슷하면 뽑힌다.
const NOTES_K = 3;
const b64ToVec = (b) => { const s = atob(b), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return new Float32Array(u.buffer); };
const vecToB64 = (v) => { const u = new Uint8Array(new Float32Array(v).buffer); let s = ""; for (const x of u) s += String.fromCharCode(x); return btoa(s); };
const qVecOf = (qid) => QEMB ? QEMB.vectors.subarray(G.qIndex[qid] * QEMB.dim, (G.qIndex[qid] + 1) * QEMB.dim) : null;
const msgVec = new WeakMap(); // 채팅 메시지 → 그 질문의 임베딩 (메모리에만. 새로고침 후 남긴 피드백은 글자 비교로 고름)
function relevantNotes(text, qv) {
  const ns = (S.notes || []).filter((n) => n.verdict === "wrong" && n.mine);
  if (ns.length <= NOTES_K) return ns;
  const score = (n) => {
    if (qv && n.vec) { const v = b64ToVec(n.vec); let d = 0; for (let k = 0; k < v.length; k++) d += v[k] * qv[k]; return d; }
    return textSim(text, `${n.question} ${n.mine}`);
  };
  return ns.map((n) => [score(n), n]).sort((a, b) => b[0] - a[0]).slice(0, NOTES_K).map(([, n]) => n);
}

const chatHistory = () => {
  const out = [], c = S.chat || [];
  for (let i = 0; i < c.length - 1; i++) if (c[i].role === "user" && c[i + 1].role === "clone" && c[i + 1].answer) out.push({ user: c[i].text, clone: c[i + 1].answer.answer });
  return out.slice(-2);
};

function note(text, chips) { S.chat.push({ role: "clone", kind: "note", text, chips }); }

async function ask(text, qidOverride = null) {
  text = text.trim();
  if (!text) return;
  const m = qidOverride || (/^q\d{3}$/i.test(text) ? text.toLowerCase() : null);
  const hist = chatHistory();
  S.chat.push({ role: "user", text: m && qidOverride ? Q(m).q : text });
  ui.draft = "";
  if (nAnswers() < MIN_CHAT) { note(`아직 너에 대해 아는 게 너무 적어. 질문 ${MIN_CHAT}개만 먼저 답해 줘!`, [["go", "train", "🌱 질문 답하러 가기"]]); return; }
  const md = profileMd(), canLlm = hasKey();
  if (m) {
    if (!(m in G.qIndex)) { note(`${m}이라는 질문은 없어.`); return; }
    if (isEvalQ(m) && !S.eval.done) { note("그건 블라인드 평가 문제라서 평가가 끝난 뒤에 물어봐 줘."); return; }
    const p = predict(G, m, S.answers), chosen = new Set(chosenNodes(G, S.answers, m));
    const contrib = p.pick ? contributions(G, nodeOf(G, m, p.pick), chosen) : [];
    const pos = contrib.filter((c) => c.w > 0).sort((a, b) => b.w - a.w).slice(0, 4), neg = contrib.filter((c) => c.w < 0).sort((a, b) => a.w - b.w).slice(0, 2);
    const msg = { role: "clone", kind: "mc", qid: m, pick: p.pick, confidence: p.confidence, nChosen: p.nChosen, scores: p.scores.map((x) => +x.toFixed(3)),
      contrib: [...pos, ...neg].map((c) => { const it = item(G, c.node); return { qid: it.qid, l: it.node_id.slice(-1), w: +c.w.toFixed(3) }; }) };
    if (canLlm && p.pick) {
      const L = llm();
      msg.answer = await cloneAnswer(L, md, { text: Q(m).q, options: Q(m).opts }, evidenceForQuestion(G, m, S.answers, L.compact ? 8 : 10), { letter: p.pick, confidence: p.confidence }, hist, relevantNotes(Q(m).q, qVecOf(m)));
    }
    S.chat.push(msg);
    return;
  }
  const { order, how, qv } = await retrieve(text);
  const msg = { role: "clone", kind: "free", how, near: order.slice(0, 3).map(([s, q]) => [+s.toFixed(3), q]) };
  if (qv) msgVec.set(msg, qv);
  if (canLlm) {
    const evidence = order.filter(([, q]) => S.answers[q]).slice(0, 10).map(([, q]) => item(G, nodeOf(G, q, S.answers[q])));
    msg.answer = await cloneAnswer(llm(), md, { text }, evidence, null, hist, relevantNotes(text, qv));
  }
  S.chat.push(msg);
  if (!canLlm) note("LLM 키를 넣으면 이 질문에 내 말로 답해 줄게.", [["go", "settings", "🔑 키 넣기"]]);
}

async function lockRound(which) {
  const qids = which === "r1" ? evalQids() : SETS.eval_E2;
  const ans = Object.fromEntries(Object.entries(S.answers).filter(([q]) => !isEvalQ(q) || (which === "r2" && SETS.eval_E1.includes(q))));
  const preds = {};
  for (const q of qids) { const p = predict(G, q, ans); preds[q] = { graph: { pick: p.pick, top2: p.top2, scores: p.scores.map((x) => +x.toFixed(3)), confidence: p.confidence } }; }
  const L = llm(), md = profileMd();
  const picks = await llmPicks(L, G, md, qids, ans, (i, n) => { ui.busy = `클론이 예측하는 중 ${i}/${n}`; render(); });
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

function sendFeedback(i, actual, reason) {
  const m = S.chat[i];
  return busy("피드백을 반영하는 중", async () => {
    const fb = addFeedbackRecord(m.qid, m.pick, actual, reason, "chat");
    const log = await updateClaims([fb], hasKey());
    m.fbDone = fb.verdict === "correct" ? `고마워! 맞힌 걸로 기억해 둘게.${log.length ? ` 프로필 주장 ${log.length}개에 근거로 붙였어.` : ""}`
      : `알려 줘서 고마워. 너는 "${optText(m.qid, actual)}" 쪽이구나.${log.length ? ` 프로필 주장 ${log.length}개를 고쳤어.` : " 다음부터 반영할게."}`;
    m.fbOpen = false;
    save();
  });
}

function recordNote(i, verdict, mine) {
  const m = S.chat[i], user = S.chat[i - 1];
  (S.notes ||= []).push({ id: `n${String(S.notes.length + 1).padStart(3, "0")}`, question: user?.role === "user" ? user.text : "", clone: m.answer?.answer || "",
    verdict, mine, near: (m.near || []).map(([, q]) => q), t: now(), ...(msgVec.has(m) ? { vec: vecToB64(msgVec.get(m)) } : {}) });
  m.fbOpen = false;
  m.fbDone = verdict === "correct" ? "고마워! 맞힌 걸로 기억해 둘게." : "알려 줘서 고마워. 비슷한 상황이 오면 네 말대로 답할게.";
  save(); render();
}

const readReasons = () => document.querySelectorAll("[data-reason]").forEach((x) => { S.eval.e1[x.dataset.reason].reason = x.value.trim(); });

const actions = {
  go(el) { ui.view = el.dataset.v; ui.menu = false; ui.err = ""; ui.trainDone = false; render(); },
  menu() { ui.menu = !ui.menu; render(); },
  closeToast() { ui.err = ui.info = ""; render(); },
  closePop() { ui.pop = ""; render(); },
  pop(el) {
    const q = el.dataset.q, a = S.answers[q];
    ui.pop = `<b>${esc(qTitle(q))}</b><br>${esc(Q(q).q)}<br>→ 내 답: ${a ? esc(optText(q, a)) : "아직 안 답함"}`; render();
  },
  saveKeys() { for (const k of ["groqKey", "groqModel", "geminiKey"]) K[k] = $(`#${k}`).value.trim(); K.backend = "groq"; saveKeys(); ui.info = "저장했어요."; render(); },
  clearKeys() { K = { backend: "groq", groqKey: "", groqModel: "", geminiKey: "" }; saveKeys(); render(); },
  testKey() { actions.saveKeys(); ui.info = ""; return busy("연결 확인 중", async () => { await llm().json("숫자 1을 ok 칸에 넣어 JSON으로 답하라.", { type: "object", properties: { ok: { type: "integer" } }, required: ["ok"] }, null, 50); ui.info = "연결됐어요!"; }); },
  saveName() { S.name = $("#name").value.trim(); S.mode = $("#mode").value; ui.cur = 0; save(); ui.info = "저장했어요."; render(); },
  answer(el) {
    const qs = trainQids(), qid = qs[ui.cur];
    const before = nTrainDone();
    S.answers[qid] = el.dataset.l; S.answerLog[qid] = { t: now(), source: "survey" }; save();
    const n = nTrainDone();
    if ((before < MIN_TRAIN && n >= MIN_TRAIN) || n === qs.length) { ui.trainDone = true; return render(); }
    const next = qs.findIndex((q, k) => k > ui.cur && !S.answers[q]);
    ui.cur = next >= 0 ? next : Math.min(qs.length - 1, ui.cur + 1);
    render();
  },
  trainMore() { ui.trainDone = false; actions.nextEmpty(); },
  prev() { ui.cur = Math.max(0, ui.cur - 1); render(); },
  nextEmpty() { const qs = trainQids(), i = qs.findIndex((q, k) => k > ui.cur && !S.answers[q]), j = i >= 0 ? i : qs.findIndex((q) => !S.answers[q]); if (j >= 0) ui.cur = j; render(); },
  wake() {
    if (!hasKey()) { ui.view = "settings"; ui.menu = false; ui.info = "클론을 깨우려면 LLM 키가 필요해요."; return render(); }
    if (S.profile?.claims && S.profile.changelog?.length && !confirm("다시 쓰면 피드백으로 고친 주장이 사라져요. 계속할까요?")) return;
    return busy("클론이 깨어나는 중", async () => {
      reproject();
      const L = llm(), { claims, attempts } = await writeProfile(L, S.profile.graph);
      Object.assign(S.profile, { claims, claims_at: now(), claims_n_answers: nAnswers(), model: L.model, attempts, changelog: [] });
      if (ui.view === "chat") note("깼다! 네 답을 정리해서 나는 이런 사람이라고 적어 뒀어. 이제 뭐든 물어봐.", [["go", "profile", "🪞 내 프로필 보기"]]);
      save();
    });
  },
  ask() { const t = $("#ask").value; if (!t.trim()) return; ui.draft = t; return busy("클론이 생각하는 중", async () => { await ask(t); save(); }); },
  suggest(el) { return busy("클론이 생각하는 중", async () => { await ask(el.dataset.t); save(); }); },
  askRandom() {
    // 안 답한 질문을 먼저 고르고, 다 답했으면 아무 질문이나 (그 질문의 내 답은 빼고 예측하므로 맞혀 보기가 된다)
    const pool = G.qs.map((q) => q.qid).filter((q) => S.eval.done || !isEvalQ(q)), unanswered = pool.filter((q) => !S.answers[q]);
    const left = unanswered.length ? unanswered : pool;
    const q = left[Math.floor(Math.random() * left.length)];
    return busy("클론이 생각하는 중", async () => { await ask(q, q); save(); });
  },
  fbOk(el) { const i = +el.dataset.i; return sendFeedback(i, S.chat[i].pick, ""); },
  fbFreeOk(el) { recordNote(+el.dataset.i, "correct", ""); },
  fbFreeSend(el) {
    const i = +el.dataset.i, mine = ($(`#fbMine${i}`)?.value || "").trim();
    if (!mine) { ui.err = "나라면 어떻게 할지 한 줄 적어 줘."; render(); return; }
    recordNote(i, "wrong", mine);
  },
  nearOpen(el) { const m = S.chat[+el.dataset.i]; m.nearQ = nearTodo(m)[0] || null; render(); },
  nearAns(el) {
    const m = S.chat[+el.dataset.i], q = m.nearQ;
    S.answers[q] = el.dataset.l; S.answerLog[q] = { t: now(), source: "chat-near" };
    m.nearQ = null; m.nearDone = `"${optText(q, el.dataset.l)}"로 기억해 둘게. (답 ${nAnswers()}개)`;
    if (S.profile?.claims) reproject();
    save(); render();
  },
  fbOpen(el) { S.chat[+el.dataset.i].fbOpen = true; render(); },
  fbSel(el) { const reason = $(`#fbReason${el.dataset.i}`)?.value || ""; S.chat[+el.dataset.i].fbSel = el.dataset.l; render(); const r = $(`#fbReason${el.dataset.i}`); if (r) r.value = reason; },
  fbSend(el) { const i = +el.dataset.i; return sendFeedback(i, S.chat[i].fbSel, ($(`#fbReason${i}`)?.value || "").trim()); },
  clearChat() { if (confirm("대화를 지울까요? 답과 프로필은 그대로예요.")) { S.chat = []; ui.menu = false; save(); render(); } },
  lockR1() { return busy("1차 예측을 잠그는 중", () => lockRound("r1")); },
  lockR2() { return busy("2차 예측을 잠그는 중", () => lockRound("r2")); },
  applyEvalFb() { readReasons(); return busy("피드백을 반영하는 중", applyEvalFeedback); },
  evalAnswer(el) {
    const { part, q, l } = el.dataset;
    readReasons();
    S.eval[part][q] = { choice: l, t: now(), reason: "" };
    if (part === "e2" && SETS.eval_E2.every((x) => S.eval.e2[x])) {
      S.eval.done = true; S.eval.done_at = now();
      for (const x of SETS.eval_E2) { S.answers[x] = S.eval.e2[x].choice; S.answerLog[x] = { t: now(), source: "eval-E2" }; }
    }
    save(); render();
  },
  resetEval() { if (confirm("평가 기록을 지울까요? (같은 문항으로 다시 하면 더는 블라인드가 아니에요)")) { S.eval = blankEval(); save(); render(); } },
  export: exportJson,
  async sample(el) {
    if (nAnswers() && !confirm("지금 데이터를 덮어써요. 계속할까요?")) return;
    const o = await (await fetch(`data/sample_${el.dataset.n}.json`)).json();
    ui.info = importObj(o, "시연용 가상 인물: ");
    if (ui.view === "landing") ui.view = "chat";
    render();
  },
  resetAll() { if (confirm("답·프로필·피드백·평가·대화를 모두 지울까요?")) { S = blank(); save(); render(); } },
};

document.addEventListener("click", (e) => {
  const a = e.target.closest("[data-act]");
  if (!a || !actions[a.dataset.act]) return;
  if (ui.busy && !["menu", "closeToast", "closePop", "pop", "go"].includes(a.dataset.act)) return;
  actions[a.dataset.act](a);
});
document.addEventListener("input", (e) => { if (e.target.id === "ask") { ui.draft = e.target.value; autosize(e.target); } });
document.addEventListener("keydown", (e) => {
  if (e.target.id === "ask" && e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!ui.busy) actions.ask(); }
});
document.addEventListener("change", async (e) => {
  if (e.target.id !== "importFile" || !e.target.files[0]) return;
  try { ui.info = importObj(JSON.parse(await e.target.files[0].text())); } catch (err) { ui.err = String(err.message || err); }
  render();
});

async function init() {
  const [qs, gj, sets] = await Promise.all(["questions", "graph", "sets"].map((f) => fetch(`data/${f}.json`).then((r) => r.json())));
  G = makeGraph(gj, qs); SETS = sets; bigram = makeBigramIndex(qs);
  S.chat ||= [];
  try {
    const e = await fetch("data/q_emb.json");
    if (e.ok) { const j = await e.json(); const b = atob(j.vectors), buf = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) buf[i] = b.charCodeAt(i); QEMB = { ...j, vectors: new Float32Array(buf.buffer) }; }
  } catch (err) { console.warn("q_emb.json 없음: 글자 비교로 검색", err); }
  render();
}
init();
