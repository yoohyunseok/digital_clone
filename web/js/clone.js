// 판단은 그래프, 문장은 LLM. 프롬프트·검사 규칙은 scripts/write_profile_md.py, clone_chat_demo.py, eval_profile.py, feedback.py와 같다.
import { LETTERS, isLetter, allowedIds, evidenceForQuestion, judgeFeedback, SUPPORT_T } from "./graph.js";

export const KINDS = { summary: "요약", principle: "판단 원칙", condition: "조건", unconfirmed: "미확인" };
export const BANNED = ["MBTI", "성격 유형", "내향", "외향", "불안", "트라우마", "우울", "애착", "강박", "자존감"];
const QID_RE = /q\d{3}/;

// ---------- 프로필 (write_profile_md.py) ----------
const CLAIMS_SCHEMA = { type: "object", properties: { claims: { type: "array", items: { type: "object", properties: {
  kind: { type: "string", enum: Object.keys(KINDS) }, text: { type: "string" },
  evidence_ids: { type: "array", items: { type: "string" } }, counter_ids: { type: "array", items: { type: "string" } } },
  required: ["kind", "text", "evidence_ids", "counter_ids"] } } }, required: ["claims"] };

const PROFILE_SYSTEM = `너는 한 사람의 질문 응답 기록을 정리하는 작성자다. 판단은 이미 그래프가 했고, 너는 그 결과를 문장으로 옮긴다.
규칙:
- 아래 기록에 있는 질문과 그 사람이 고른 선택만 근거로 쓴다. 기록에 없는 사실, 성격 유형, 심리 상태, 과거 경험, 동기를 추측하지 않는다.
- 각 주장은 한두 문장의 한국어로 쓰고, "~하는 편이다", "~를 우선한다"처럼 관찰된 선택 경향으로 표현한다.
- evidence_ids에는 그 주장을 직접 뒷받침하는 질문 번호(qNNN)를 2~6개 넣는다. 기록에 있는 번호만 쓴다.
- counter_ids에는 그 주장과 어긋나는 선택의 질문 번호를 넣는다(없으면 빈 배열). 긴장 목록이 주된 출처다.
- 본문(text)에는 질문 번호를 쓰지 않는다.
- 구성: summary 2~3개, principle 성향 군집마다 1개(최대 10개), condition 긴장 목록에서 3~6개("평소에는 A지만 B 상황에서는 C" 꼴), unconfirmed 1~3개(기록이 적거나 연결이 없는 영역).
- 전체 분량은 한국어 1,500~2,500자 안팎.`;

export function renderProfileInput(p, compact) {
  const [qlen, nEv, nTens, nUnc] = compact ? [30, 4, 8, 2] : [70, 99, 99, 99];
  const line = (e) => compact ? `  - ${e.qid} ${e.question.slice(0, qlen)}… → ${e.chosen}`
    : `  - ${e.qid} [${e.category}] ${e.question.slice(0, qlen)} → 고른 선택: ${e.chosen}`;
  const out = [`응답 수: ${p.n_answers}`, "", "## 성향 군집 (함께 고르는 경향이 강한 선택 묶음)"];
  for (const t of p.tendencies) {
    out.push(`${t.id} (선택 ${t.size}개, 주요 카테고리: ${Object.keys(t.categories).join(", ")})`);
    out.push(...t.evidence.slice(0, nEv).map(line));
  }
  out.push("", "## 긴장 (반대 방향으로 판단되는 선택 쌍 → 조건·예외 후보)");
  for (const c of p.tensions.slice(0, nTens)) {
    out.push(`${c.id}: ${c.a.qid} '${c.a.chosen}' ↔ ${c.b.qid} '${c.b.chosen}'`);
    if (!compact) out.push(`    (${c.a.question.slice(0, 50)} / ${c.b.question.slice(0, 50)})`);
  }
  out.push("", "## 연결이 없는 선택 (미확인 영역 후보)");
  for (const u of p.unconfirmed) {
    out.push(`${u.category}: ${u.count}개 / 이 카테고리 응답 ${u.total_in_category}개`);
    out.push(...u.items.slice(0, nUnc).map(line));
  }
  return out.join("\n");
}

export function checkClaims(claims, okIds) {
  const errs = [];
  if (!claims.some((c) => c.kind === "summary") || !claims.some((c) => c.kind === "principle")) errs.push("summary와 principle이 각각 1개 이상 있어야 한다");
  claims.forEach((c, i) => {
    c.counter_ids ||= []; c.evidence_ids ||= [];
    if (!(c.kind in KINDS) || !c.text) { errs.push(`주장 ${i + 1}: kind(${Object.keys(KINDS).join("/")})와 text가 있어야 한다`); return; }
    if (!c.evidence_ids.length) errs.push(`주장 ${i + 1}: 근거 번호가 없다`);
    const bad = [...c.evidence_ids, ...c.counter_ids].filter((x) => !okIds.has(x));
    if (bad.length) errs.push(`주장 ${i + 1}: 기록에 없는 번호 ${JSON.stringify(bad)}`);
    if (QID_RE.test(c.text)) errs.push(`주장 ${i + 1}: 본문에 질문 번호를 썼다`);
    const hit = BANNED.filter((w) => c.text.includes(w));
    if (hit.length) errs.push(`주장 ${i + 1}: 금지 표현 ${JSON.stringify(hit)}`);
  });
  return errs;
}

export async function writeProfile(llm, profile, maxRetries = 2) {
  const ok = allowedIds(profile);
  let prompt = "다음 기록으로 프로필 주장 목록을 작성하라.\n\n" + renderProfileInput(profile, llm.compact), errs = [];
  for (let a = 0; a <= maxRetries; a++) {
    const out = await llm.json(prompt, CLAIMS_SCHEMA, PROFILE_SYSTEM);
    const claims = out.claims || [];
    errs = checkClaims(claims, ok);
    if (!errs.length) return { claims, attempts: a + 1 };
    prompt += "\n\n## 이전 답의 문제 (모두 고쳐서 다시 작성하라)\n" + errs.map((e) => `- ${e}`).join("\n");
  }
  throw new Error("인용 검사 실패: " + errs.join("; "));
}

export function renderProfileMd(claims, nAnswers) {
  const md = ["# PROFILE", "", `응답 ${nAnswers}개를 공통 그래프에 투영한 결과를 바탕으로 작성. 괄호 안 번호는 근거 질문(반례는 어긋나는 선택). 기록에 없는 내용은 추측하지 않았다.`, ""];
  for (const [kind, title] of Object.entries(KINDS)) {
    const cs = claims.filter((c) => c.kind === kind);
    if (!cs.length) continue;
    md.push(`## ${title}`, "");
    for (const c of cs) md.push(`- ${c.text}${c.note ? " [반례 누적]" : ""} (근거: ${c.evidence_ids.join(", ")}${c.counter_ids.length ? " · 반례: " + c.counter_ids.join(", ") : ""})`);
    md.push("");
  }
  return md.join("\n");
}

// ---------- 평가용 선택 (eval_profile.py의 B+프로필+LLM; 근거는 전체 그래프 |w| 상위, 그래프 점수는 주지 않음) ----------
const PICK_SYSTEM = "너는 한 사람의 클론이다. 아래 프로필과 그 사람이 실제로 고른 답만 근거로, 새 질문에서 그 사람이 고를 선택지를 예측한다. " +
  "일반적인 정답이나 너의 선호가 아니라 이 사람의 기록이 가리키는 쪽을 고른다. 질문마다 first는 가장 가능성 높은 선택, second는 그다음(first와 달라야 함).";
const pickSchema = (qids) => ({ type: "object", properties: { answers: { type: "array", items: { type: "object", properties: {
  qid: { type: "string", enum: qids }, first: { type: "string", enum: [...LETTERS] }, second: { type: "string", enum: [...LETTERS] } },
  required: ["qid", "first", "second"] } } }, required: ["answers"] });

function pickPrompt(profileMd, items, compact) {
  const qlen = compact ? 40 : 80;
  const lines = [profileMd, "", `아래 ${items.length}개 질문 각각에 대해 이 사람이 고를 선택지를 예측하라. 질문마다 그 질문의 근거 답을 참고한다.`];
  for (const it of items) {
    lines.push("", `## ${it.qid}`, it.question, ...it.options.map((t, i) => `${LETTERS[i]}. ${t}`), "근거 답:");
    lines.push(...it.evidence.map((e) => `- ${e.qid}: ${e.question.slice(0, qlen)} → 고른 선택: ${e.chosen}`));
  }
  return lines.join("\n");
}

export async function llmPicks(llm, g, profileMd, qids, answers, onProgress = () => {}) {
  const nEv = llm.compact ? 8 : 10, batch = llm.compact ? 4 : 10, got = {};
  const items = qids.map((q) => { const Q = g.qs[g.qIndex[q]]; return { qid: q, question: Q.q, options: Q.opts, evidence: evidenceForQuestion(g, q, answers, nEv) }; });
  const ask = async (part) => {
    const out = await llm.json(pickPrompt(profileMd, part, llm.compact), pickSchema(part.map((i) => i.qid)), PICK_SYSTEM, 40 * part.length + 150);
    for (const a of out.answers || []) {
      if (a && part.some((i) => i.qid === a.qid) && isLetter(a.first) && isLetter(a.second) && !got[a.qid]) got[a.qid] = { first: a.first, second: a.second };
    }
  };
  for (let i = 0; i < items.length; i += batch) { await ask(items.slice(i, i + batch)); onProgress(Math.min(i + batch, items.length), items.length); }
  for (const it of items) if (!got[it.qid]) { await ask([it]); got[it.qid] ||= { first: "", second: "" }; }
  return got;
}

// ---------- 클론 답변 (clone_chat_demo.py --answer) ----------
const ANSWER_SCHEMA = { type: "object", properties: {
  predicted_choice: { type: "string", enum: [...LETTERS] }, confidence: { type: "string", enum: ["높음", "보통", "낮음"] }, answer: { type: "string" },
  evidence: { type: "array", items: { type: "object", properties: { qid: { type: "string" }, why: { type: "string" } }, required: ["qid", "why"] } },
  counterevidence: { type: "array", items: { type: "object", properties: { qid: { type: "string" }, why: { type: "string" } }, required: ["qid", "why"] } },
  follow_up: { type: "string" } }, required: ["predicted_choice", "confidence", "answer", "evidence", "counterevidence", "follow_up"] };
// 채팅용 말투: 그 사람 본인처럼 1인칭 반말. 평가용 선택(PICK_SYSTEM)은 이 프롬프트를 쓰지 않으므로 평가 결과와는 무관하다.
const ANSWER_SYSTEM = "너는 한 사람의 디지털 클론이다. 주어진 PROFILE과 '근거 답' 목록에 있는 내용만 써서, 그 사람 본인이 친구에게 말하듯 1인칭('나라면')의 편한 반말로 한국어 2~4문장으로 답한다. " +
  "evidence와 counterevidence에는 근거 답 목록의 질문 번호만 쓴다. 기록에 없는 성격·경험·감정을 지어내지 않는다. " +
  "follow_up에는 판단이 갈릴 만한 조건을 확인하는 짧은 되묻기 질문 하나를 쓴다.";
const FREE_SCHEMA = { type: "object", properties: Object.fromEntries(Object.entries(ANSWER_SCHEMA.properties).filter(([k]) => k !== "predicted_choice")),
  required: ANSWER_SCHEMA.required.filter((k) => k !== "predicted_choice") };

// question: {text, options?}; evidence: [{qid, question, chosen}]; pick: 그래프가 정한 선택(있으면 그대로 쓰게 함)
// history: 앞선 대화 [{user, clone}] (최근 것만, 맥락용. 근거로 인용하지는 않음)
// notes: 새 질문에 사용자가 "아니야, 나라면…"으로 직접 고쳐 준 말 [{question, clone, mine}] (채팅에서만 씀. 블라인드 평가 예측(llmPicks)에는 넣지 않는다)
export async function cloneAnswer(llm, profileMd, question, evidence, pick = null, history = [], notes = []) {
  const ids = new Set(evidence.map((e) => e.qid)), qlen = llm.compact ? 50 : 80;
  const lines = [profileMd || "(프로필 없음)", "", "## 근거 답", ...evidence.map((e) => `- ${e.qid}: ${e.question.slice(0, qlen)} → 고른 선택: ${e.chosen}`),
    ...(notes.length ? ["", "## 본인이 직접 고쳐 준 말 (그 사람의 실제 생각. 번호로 인용하지 말고, 비슷한 상황이면 이쪽을 따른다)",
      ...notes.flatMap((n) => [`- 상황: ${n.question.slice(0, 120)}`, `  클론이 틀린 답: ${n.clone.slice(0, 150)}`, `  본인: ${n.mine.slice(0, 200)}`])] : []),
    ...(history.length ? ["", "## 앞선 대화 (맥락만 참고)", ...history.flatMap((h) => [`사용자: ${h.user.slice(0, 200)}`, `클론: ${h.clone.slice(0, 300)}`])] : []),
    "", "## 질문", question.text, ...(question.options || []).map((t, i) => `${LETTERS[i]}. ${t}`)];
  if (pick) lines.push("", `선택은 이미 정해졌다: ${pick.letter} (확신 ${pick.confidence}). predicted_choice와 confidence는 이 값을 그대로 쓰고, 그 이유를 근거 답으로 설명하라.`);
  let prompt = lines.join("\n"), out, bad = [];
  for (let a = 0; a < 3; a++) {
    out = await llm.json(prompt, question.options ? ANSWER_SCHEMA : FREE_SCHEMA, ANSWER_SYSTEM, 900);
    bad = [...(out.evidence || []), ...(out.counterevidence || [])].map((e) => e.qid).filter((q) => !ids.has(q));
    if (!bad.length) break;
    prompt += `\n\n이전 답이 근거 목록에 없는 번호 ${JSON.stringify(bad)}를 인용했다. 목록에 있는 번호만 쓰라.`;
  }
  if (bad.length) throw new Error(`근거 인용 검사 실패: ${bad}`);
  if (pick) { out.predicted_choice = pick.letter; out.confidence = pick.confidence; }
  return out;
}

// ---------- 피드백 (feedback.py, 여러 건을 한 번에 반영 가능) ----------
const REWRITE_SCHEMA = { type: "object", properties: { claims: { type: "array", items: { type: "object", properties: {
  i: { type: "integer" }, text: { type: "string" } }, required: ["i", "text"] } } }, required: ["claims"] };
const REWRITE_SYSTEM = `너는 한 사람의 프로필 주장을 고치는 작성자다. 사용자가 클론의 예측에 피드백을 줬고, 그래프가 이미
어느 주장과 맞는지(동의) 어긋나는지(반례)를 판정했다. 너는 그 판정에 맞게 주장 문장만 고친다.
규칙: 한두 문장 한국어, 관찰된 선택 경향으로만 쓴다. 기록에 없는 성격·심리·동기를 추측하지 않는다.
반례가 붙은 주장은 언제 그렇지 않은지(조건)를 드러내게 고치고, 동의가 붙은 주장은 뜻을 바꾸지 않는다.
문장에 질문 번호(qNNN)나 피드백 번호(fNNN)를 쓰지 않는다. 출력: {"claims": [{"i": 번호, "text": 고친 문장}]}`;

// fbs: [{id, qid, predicted, verdict, actual, reason, oldAnswer}] (answers에는 이미 반영된 상태). claims는 제자리에서 바뀐다.
// 규칙: 반대(opposite_a1 ≥ p95) → 반례, 아니고 support ≥ 0.5 → 근거, 근거였던 질문의 답이 바뀌면 반례로 옮김,
//       판단 원칙은 반례 ≥ 근거/2 이면 조건으로 내림. 바뀐 주장만 LLM이 한 번에 고친다(llm 없으면 문장 그대로).
export async function applyFeedback(g, claims, fbs, answers, llm = null) {
  const changed = new Map(), before = new Map();
  for (const fb of fbs) {
    const answerChanged = fb.oldAnswer && fb.oldAnswer !== fb.actual;
    for (const [i, how, v] of judgeFeedback(g, claims, fb.qid, fb.actual, answers)) {
      const c = claims[i];
      if (!before.has(i)) before.set(i, c.text);
      const note = changed.get(i) || [];
      if (how === "moved") {
        if (!answerChanged) continue;
        c.evidence_ids = c.evidence_ids.filter((q) => q !== fb.qid); c.counter_ids.push(fb.qid);
        note.push(`${fb.id}: 근거였던 질문의 답이 바뀌어 반례로 옮김`);
      } else if (how === "conflict") { c.counter_ids.push(fb.id); note.push(`${fb.id}: 반례 (반대 관계 ${v.toFixed(2)})`); }
      else { c.evidence_ids.push(fb.id); note.push(`${fb.id}: 동의 (함께 고름 ${v.toFixed(2)}, 기준 ${SUPPORT_T})`); }
      if (c.kind === "principle" && c.counter_ids.length >= c.evidence_ids.length / 2) {
        c.kind = "condition"; c.note = "반례 누적"; note.push("판단 원칙에서 조건으로 내림");
      }
      changed.set(i, note);
    }
  }
  let rewritten = false;
  if (llm && changed.size) {
    const fbText = fbs.map((f) => { const Q = g.qs[g.qIndex[f.qid]]; return `- 질문 '${Q.q.slice(0, 60)}'에 사용자가 '${Q.opts[LETTERS.indexOf(f.actual)]}'를 골랐다(클론 예측 ${f.verdict === "correct" ? "맞음" : "틀림"}). 이유: ${f.reason || "없음"}`; });
    const items = [...changed].map(([i, n]) => `${i}. [${KINDS[claims[i].kind]}] ${claims[i].text}  ← 이번 피드백: ${n.join("; ")}`);
    let prompt = `피드백:\n${fbText.join("\n")}\n\n고칠 주장:\n${items.join("\n")}`;
    for (let a = 0; a < 3 && !rewritten; a++) {
      const out = await llm.json(prompt, REWRITE_SCHEMA, REWRITE_SYSTEM, 1500);
      const got = new Map((out.claims || []).filter((c) => c && Number.isInteger(c.i)).map((c) => [c.i, c.text || ""]));
      const errs = [...changed.keys()].filter((i) => !got.get(i)).map((i) => `${i}번이 빠졌다`)
        .concat([...got].filter(([, t]) => /[qf]\d{3}/.test(t)).map(([i]) => `${i}번: 번호를 문장에 썼다`))
        .concat([...got].filter(([, t]) => BANNED.some((w) => t.includes(w))).map(([i]) => `${i}번: 금지 표현`));
      if (!errs.length) { for (const i of changed.keys()) claims[i].text = got.get(i); rewritten = true; }
      else prompt += "\n\n## 이전 답의 문제\n" + errs.map((e) => `- ${e}`).join("\n");
    }
  }
  return [...changed].map(([i, notes]) => ({ claim: i, change: notes.join("; "), before: before.get(i), after: claims[i].text, rewritten }));
}

// ---------- 자유 질문 검색: Gemini 임베딩(있으면) 또는 글자 2-gram TF-IDF ----------
const grams = (s) => { const t = s.replace(/\s+/g, " "), out = new Map(); for (let i = 0; i < t.length - 1; i++) { const b = t.slice(i, i + 2); out.set(b, (out.get(b) || 0) + 1); } return out; };
export function makeBigramIndex(qs) {
  const docs = qs.map((q) => grams(`${q.title} ${q.q} ${q.opts.join(" ")}`)), df = new Map();
  docs.forEach((d) => d.forEach((_, b) => df.set(b, (df.get(b) || 0) + 1)));
  const idf = (b) => Math.log((qs.length + 1) / ((df.get(b) || 0) + 1)) + 1;
  const vec = (m) => { const v = new Map(); let n = 0; m.forEach((c, b) => { const x = c * idf(b); v.set(b, x); n += x * x; }); n = Math.sqrt(n) || 1; v.forEach((x, b) => v.set(b, x / n)); return v; };
  const dv = docs.map(vec);
  return (text) => { const q = vec(grams(text)); return dv.map((d) => { let s = 0; q.forEach((x, b) => { s += x * (d.get(b) || 0); }); return s; }); };
}

// 두 글 사이의 글자 2-gram 코사인 유사도 (임베딩이 없을 때 고쳐 준 말 고르기에 씀)
export function textSim(a, b) {
  const x = grams(a), y = grams(b); let d = 0, nx = 0, ny = 0;
  x.forEach((c, g) => { nx += c * c; d += c * (y.get(g) || 0); }); y.forEach((c) => { ny += c * c; });
  return d / (Math.sqrt(nx * ny) || 1);
}

export function embSims(qEmb, qv) {
  const n = qEmb.vectors.length / qEmb.dim, out = new Array(n).fill(0);
  for (let i = 0; i < n; i++) { let s = 0; for (let k = 0; k < qEmb.dim; k++) s += qEmb.vectors[i * qEmb.dim + k] * qv[k]; out[i] = s; }
  return out;
}
