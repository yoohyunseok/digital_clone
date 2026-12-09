// 웹 데모의 블라인드 평가 흐름을 가상 페르소나로 끝까지 돌려 보는 점검용 스크립트 (Node 18+).
// 화면 대신 페르소나 답이 "사용자 답"이 된다. 같은 모듈(graph.js, clone.js, llm.js)을 쓰고, 결과를 웹 내보내기와 같은 형식으로 쓴다.
// 키는 .env(GEMINI_API_KEY / GROQ_API_KEY)에서 읽고 출력하지 않는다. 페르소나는 평가용으로만 쓴다(흔들린답 파일은 읽지 않음).
// 사용: node web/test/sim_eval.mjs 김도윤 groq [--no-llm]   → data/web_eval/sim/<이름>_<백엔드>.json
import fs from "fs";
import path from "path";
import { fileURLToPath, pathToFileURL } from "url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const W = path.join(ROOT, "web");
const imp = (f) => import(pathToFileURL(path.join(W, "js", f)).href);
const { makeGraph, predict, buildProfile } = await imp("graph.js");
const { LLM } = await imp("llm.js");
const { writeProfile, renderProfileMd, llmPicks, applyFeedback } = await imp("clone.js");

const [name = "김도윤", backend = "groq"] = process.argv.slice(2);
const noLlm = process.argv.includes("--no-llm");
const env = Object.fromEntries(fs.readFileSync(path.join(ROOT, ".env"), "utf8").split(/\r?\n/).filter((l) => l.includes("="))
  .map((l) => [l.slice(0, l.indexOf("=")).trim(), l.slice(l.indexOf("=") + 1).trim().replace(/^["']|["']$/g, "")]));
const read = (f) => JSON.parse(fs.readFileSync(path.join(W, "data", f), "utf8"));
const G = makeGraph(read("graph.json"), read("questions.json")), SETS = read("sets.json");
const persona = read(`sample_${name}.json`).answers;
const evalQ = [...SETS.eval_E1, ...SETS.eval_E2];
const usage = { calls: 0, input: 0, output: 0 };
const L = noLlm ? null : new LLM({ backend, geminiKey: env.GEMINI_API_KEY, groqKey: env.GROQ_API_KEY, geminiModel: env.GEMINI_MODEL, groqModel: env.GROQ_MODEL },
  (u) => { usage.calls++; usage.input += u.input; usage.output += u.output; process.stdout.write(`  [LLM ${u.model} 입력 ${u.input} 출력 ${u.output}]\n`); });

const answers = Object.fromEntries(Object.entries(persona).filter(([q]) => !evalQ.includes(q)));
const graph = buildProfile(G, answers);
let claims = [];
if (L) ({ claims } = await writeProfile(L, graph));
console.log(`학습 답 ${Object.keys(answers).length}, 주장 ${claims.length}개`);

async function lock(qids, ans, md) {
  const preds = {};
  for (const q of qids) { const p = predict(G, q, ans); preds[q] = { graph: { pick: p.pick, top2: p.top2, scores: p.scores, confidence: p.confidence } }; }
  const picks = L ? await llmPicks(L, G, md, qids, ans) : {};
  for (const q of qids) preds[q].llm = picks[q] || { first: "", second: "" };
  return { t: new Date().toISOString(), model: L?.model || "none", backend, n_answers: Object.keys(ans).length, profile_md: md, preds };
}
const md1 = claims.length ? renderProfileMd(claims, graph.n_answers) : "";
const r1 = await lock(evalQ, answers, md1);
const e1 = Object.fromEntries(SETS.eval_E1.map((q) => [q, { choice: persona[q], reason: "" }]));
const fbs = SETS.eval_E1.map((q, i) => {
  const fb = { id: `f${String(i + 1).padStart(3, "0")}`, qid: q, predicted: r1.preds[q].graph.pick, actual: persona[q], reason: "", oldAnswer: null, source: "eval-E1" };
  fb.verdict = fb.predicted === fb.actual ? "correct" : "wrong";
  answers[q] = persona[q];
  return fb;
});
const log = claims.length ? await applyFeedback(G, claims, fbs, answers, L) : [];
console.log(`피드백 반영: 바뀐 주장 ${log.length}개, 문장 수정 ${log.some((r) => r.rewritten)}`);
const md2 = claims.length ? renderProfileMd(claims, Object.keys(answers).length) : "";
const r2 = await lock(SETS.eval_E2, answers, md2);
const e2 = Object.fromEntries(SETS.eval_E2.map((q) => [q, { choice: persona[q], reason: "" }]));
const out = { kind: "digital-clone-export", app_version: "web-1-sim", name: `${name}(가상)`, answers,
  eval: { r1, e1, fb: { n: fbs.length, changed_claims: log.length }, r2, e2, done: true }, feedback: fbs, usage };
const dir = path.join(ROOT, "data/web_eval/sim");
fs.mkdirSync(dir, { recursive: true });
fs.writeFileSync(path.join(dir, `${name}_${noLlm ? "nollm" : backend}.json`), JSON.stringify(out, null, 1));
console.log(`LLM 호출 ${usage.calls}회, 입력 ${usage.input}, 출력 ${usage.output} → data/web_eval/sim/`);
