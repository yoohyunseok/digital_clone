// LLM 호출 (scripts/llm_client.py의 브라우저판). 키는 브라우저(localStorage)에만 있고, 요청은 브라우저에서 제공자로 바로 간다.
// gemini: generateContent + responseSchema, temperature 0, thinking 끔. 404면 gemini-3.5-flash로 한 번 바꿈.
// groq:   OpenAI 호환 + json_object 모드(스키마는 시스템 프롬프트로), <think> 블록 제거. 429는 retry-after만큼 기다림.
export const DEFAULTS = { geminiModel: "gemini-3.5-flash", groqModel: "qwen/qwen3.8-27b", embedModel: "gemini-embedding-001" };
const FALLBACK = "gemini-3.5-flash";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export class LLM {
  constructor(cfg, onUsage = () => {}) {
    this.backend = cfg.backend;
    this.key = cfg.backend === "groq" ? cfg.groqKey : cfg.geminiKey;
    this.model = cfg.backend === "groq" ? (cfg.groqModel || DEFAULTS.groqModel) : (cfg.geminiModel || DEFAULTS.geminiModel);
    this.compact = cfg.backend === "groq"; // Groq 무료: 분당 토큰이 요청 크기 상한이라 입력을 줄인다
    this.onUsage = onUsage;
    if (!this.key) throw new Error(`${this.backend === "groq" ? "Groq" : "Gemini"} 키가 없어요. 설정 탭에서 넣어 주세요.`);
  }

  async json(prompt, schema, system, maxOut = 2500) {
    for (let attempt = 0; attempt < 5; attempt++) {
      const r = this.backend === "groq" ? await this._groq(prompt, schema, system, maxOut) : await this._gemini(prompt, schema, system);
      if (r.ok) {
        const data = await r.json();
        const { text, usage } = this.backend === "groq" ? parseGroq(data) : parseGemini(data);
        this.onUsage({ model: this.model, ...usage });
        return JSON.parse(text);
      }
      const body = await r.text();
      if (r.status === 404 && this.backend === "gemini" && this.model !== FALLBACK) { this.model = FALLBACK; continue; }
      if ([429, 500, 502, 503, 504].includes(r.status) && !/per ?day|PerDay/i.test(body) && attempt < 4) {
        const ra = parseFloat(r.headers.get("retry-after")) || parseFloat((body.match(/retry in ([\d.]+)s/) || [])[1]) || 2 ** attempt * 5;
        await sleep(Math.min(70, ra) * 1000);
        continue;
      }
      throw new Error(`${this.model} HTTP ${r.status}: ${body.slice(0, 300)}`);
    }
  }

  _gemini(prompt, schema, system) {
    const body = { contents: [{ role: "user", parts: [{ text: prompt }] }],
      generationConfig: { temperature: 0, responseMimeType: "application/json", responseSchema: schema, thinkingConfig: { thinkingBudget: 0 } } };
    if (system) body.systemInstruction = { parts: [{ text: system }] };
    return fetch(`https://generativelanguage.googleapis.com/v1beta/models/${this.model}:generateContent`, {
      method: "POST", headers: { "x-goog-api-key": this.key, "Content-Type": "application/json" }, body: JSON.stringify(body) });
  }

  _groq(prompt, schema, system, maxOut) {
    const sys = (system ? system + "\n\n" : "") + "반드시 아래 JSON 스키마에 맞는 JSON 객체 하나만 출력한다. 설명이나 생각 과정은 쓰지 않는다.\n" + JSON.stringify(schema);
    return fetch("https://api.groq.com/openai/v1/chat/completions", {
      method: "POST", headers: { Authorization: `Bearer ${this.key}`, "Content-Type": "application/json" },
      body: JSON.stringify({ model: this.model, temperature: 0, seed: 42, max_completion_tokens: maxOut,
        messages: [{ role: "system", content: sys }, { role: "user", content: prompt }], response_format: { type: "json_object" } }) });
  }
}

function parseGemini(d) {
  const um = d.usageMetadata || {};
  return { text: d.candidates[0].content.parts.map((p) => p.text || "").join(""),
    usage: { input: um.promptTokenCount || 0, output: (um.candidatesTokenCount || 0) + (um.thoughtsTokenCount || 0) } };
}

function parseGroq(d) {
  let t = d.choices[0].message.content.replace(/<think>[\s\S]*?<\/think>/g, "").trim();
  t = t.slice(t.indexOf("{"), t.lastIndexOf("}") + 1);
  const u = d.usage || {};
  return { text: t, usage: { input: u.prompt_tokens || 0, output: u.completion_tokens || 0 } };
}

// 새 자유 질문 임베딩 (Gemini 키가 있을 때만). 미리 계산한 300문항(q_emb.json)과 같은 모델·차원.
export async function embedQuery(key, text, meta) {
  const r = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${meta.model}:embedContent`, {
    method: "POST", headers: { "x-goog-api-key": key, "Content-Type": "application/json" },
    body: JSON.stringify({ content: { parts: [{ text }] }, taskType: "RETRIEVAL_QUERY", outputDimensionality: meta.dim }) });
  if (!r.ok) throw new Error(`임베딩 HTTP ${r.status}: ${(await r.text()).slice(0, 200)}`);
  const v = (await r.json()).embedding.values, n = Math.hypot(...v);
  return v.map((x) => x / n);
}
