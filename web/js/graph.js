// 공통 그래프 계산: 예측(clone_demo.py), 프로필 투영(build_profile.py), 피드백 판정(feedback.py)을 브라우저로 옮긴 것.
// 노드 번호 = 문항 순서 × 4 + 선택지(A=0 … D=3). answers는 {qid: "A"|"B"|"C"|"D"}.
export const LETTERS = "ABCD";
export const isLetter = (l) => typeof l === "string" && l.length === 1 && LETTERS.includes(l);
export const SUPPORT_T = 0.5, MIN_CLUSTER = 3, N_EVIDENCE = 6, N_TENSION = 15;

export function makeGraph(graphJson, questions) {
  const N = graphJson.n_nodes, sc = graphJson.scale, e = graphJson.edges;
  const nb = Array.from({ length: N }, () => new Map()); // j → [support, opposite_a1]
  for (let k = 0; k < e.length; k += 4) {
    const v = [e[k + 2] / sc, e[k + 3] / sc];
    nb[e[k]].set(e[k + 1], v);
    nb[e[k + 1]].set(e[k], v);
  }
  const qIndex = Object.fromEntries(questions.map((q, i) => [q.qid, i]));
  return { N, nb, oppT: graphJson.opp_t, qs: questions, qIndex };
}

export const nodeOf = (g, qid, letter) => g.qIndex[qid] * 4 + LETTERS.indexOf(letter);
export const qOfNode = (g, n) => g.qs[Math.floor(n / 4)];
export const letterOf = (n) => LETTERS[n % 4];
export const nodeId = (g, n) => `${qOfNode(g, n).qid}_${letterOf(n)}`;
export const item = (g, n) => {
  const q = qOfNode(g, n);
  return { qid: q.qid, node_id: nodeId(g, n), category: q.cat, question: q.q, chosen: q.opts[n % 4] };
};

export function chosenNodes(g, answers, excludeQid = null) {
  return Object.entries(answers).filter(([q, l]) => q !== excludeQid && q in g.qIndex && isLetter(l))
    .map(([q, l]) => nodeOf(g, q, l));
}

// 점수(선택지 o) = Σ_c [support(c,o) − opposite_a1(c,o)], c = 다른 질문에서 고른 노드 (clone_demo.py와 같은 공식)
export function predict(g, qid, answers) {
  const chosen = new Set(chosenNodes(g, answers, qid));
  const base = g.qIndex[qid] * 4;
  const scores = [0, 0, 0, 0], nEdges = [0, 0, 0, 0];
  for (let o = 0; o < 4; o++) {
    for (const [j, [s, a]] of g.nb[base + o]) if (chosen.has(j)) { scores[o] += s - a; nEdges[o]++; }
  }
  const order = [0, 1, 2, 3].sort((x, y) => scores[y] - scores[x]);
  const margin = scores[order[0]] - scores[order[1]];
  const abstain = nEdges.every((x) => x === 0) || Math.abs(margin) < 1e-9;
  return {
    qid, scores, nEdges, nChosen: chosen.size, margin,
    pick: abstain ? null : LETTERS[order[0]], top2: order.slice(0, 2).map((o) => LETTERS[o]),
    confidence: margin >= 1.0 ? "높음" : margin >= 0.3 ? "보통" : "낮음", // clone_chat_demo.py와 같은 구간
  };
}

// 선택지 노드 o에 기여한 고른 노드들 (|w| 큰 순)
export function contributions(g, o, chosenSet) {
  const out = [];
  for (const [j, [s, a]] of g.nb[o]) if (chosenSet.has(j)) out.push({ node: j, s, a, w: s - a });
  return out.sort((x, y) => Math.abs(y.w) - Math.abs(x.w));
}

// LLM에 줄 근거: 고른 노드 중 대상 네 선택지와의 |support − opposite_a1| 최댓값이 큰 k개 (eval_profile.py의 근거 순서와 같은 기준)
export function evidenceForQuestion(g, qid, answers, k = 10) {
  const chosen = new Set(chosenNodes(g, answers, qid));
  const base = g.qIndex[qid] * 4, best = new Map();
  for (let o = 0; o < 4; o++) for (const [j, [s, a]] of g.nb[base + o]) {
    if (chosen.has(j)) best.set(j, Math.max(best.get(j) || 0, Math.abs(s - a)));
  }
  return [...best].sort((x, y) => y[1] - x[1]).slice(0, k).map(([j]) => item(g, j));
}

// Louvain 군집 (가중치, 해상도 1). 노드 순서대로 훑는 결정적 버전이라 networkx(seed 42)와 군집이 조금 다를 수 있다.
export function louvain(n, edges) {
  let map = [...Array(n).keys()], curN = n, cur = edges;
  for (;;) {
    const adj = Array.from({ length: curN }, () => new Map()), k = new Array(curN).fill(0);
    let m2 = 0;
    for (const [u, v, w] of cur) {
      if (u === v) { adj[u].set(u, (adj[u].get(u) || 0) + w); k[u] += 2 * w; } else {
        adj[u].set(v, (adj[u].get(v) || 0) + w); adj[v].set(u, (adj[v].get(u) || 0) + w); k[u] += w; k[v] += w;
      }
      m2 += 2 * w;
    }
    if (m2 === 0) break;
    const c = [...Array(curN).keys()], tot = [...k];
    let moved = false, improved = true;
    while (improved) {
      improved = false;
      for (let i = 0; i < curN; i++) {
        const ci = c[i], wts = new Map();
        for (const [j, w] of adj[i]) if (j !== i) wts.set(c[j], (wts.get(c[j]) || 0) + w);
        tot[ci] -= k[i];
        let best = ci, bestGain = (wts.get(ci) || 0) - tot[ci] * k[i] / m2;
        for (const [cc, w] of wts) {
          const gain = w - tot[cc] * k[i] / m2;
          if (gain > bestGain + 1e-12) { best = cc; bestGain = gain; }
        }
        tot[best] += k[i];
        if (best !== ci) { c[i] = best; improved = moved = true; }
      }
    }
    if (!moved) break;
    const renum = new Map();
    c.forEach((x) => { if (!renum.has(x)) renum.set(x, renum.size); });
    map = map.map((x) => renum.get(c[x]));
    const agg = new Map();
    for (const [u, v, w] of cur) {
      const a = renum.get(c[u]), b = renum.get(c[v]), key = a <= b ? `${a},${b}` : `${b},${a}`;
      agg.set(key, (agg.get(key) || 0) + w);
    }
    cur = [...agg].map(([key, w]) => [...key.split(",").map(Number), w]);
    curN = renum.size;
  }
  const groups = new Map();
  map.forEach((cm, i) => { if (!groups.has(cm)) groups.set(cm, []); groups.get(cm).push(i); });
  return [...groups.values()];
}

// build_profile.py와 같은 규칙: 성향(support ≥ 0.5 군집, 크기 ≥ 3), 긴장(opposite_a1 ≥ p95, 최대 15쌍), 미확인(연결 없음)
export function buildProfile(g, answers) {
  const chosen = chosenNodes(g, answers).sort((a, b) => a - b), cset = new Set(chosen);
  const local = new Map(chosen.map((n, i) => [n, i]));
  const strong = [], tensionPairs = [];
  for (const u of chosen) for (const [v, [s, a]] of g.nb[u]) {
    if (v <= u || !cset.has(v)) continue;
    if (s >= SUPPORT_T) strong.push([local.get(u), local.get(v), s]);
    if (a >= g.oppT) tensionPairs.push([u, v, a]);
  }
  const deg = new Array(chosen.length).fill(0);
  for (const [u, v] of strong) { deg[u]++; deg[v]++; }
  const comms = louvain(chosen.length, strong).map((c) => c.map((i) => chosen[i]))
    .sort((x, y) => y.length - x.length || Math.min(...x) - Math.min(...y));
  const tendencies = [];
  for (const c of comms) {
    if (c.length < MIN_CLUSTER) continue;
    const inC = new Set(c), wdeg = new Map(c.map((n) => [n, 0]));
    for (const n of c) for (const [j, [s]] of g.nb[n]) if (inC.has(j) && s >= SUPPORT_T) wdeg.set(n, wdeg.get(n) + s);
    const ranked = [...c].sort((x, y) => wdeg.get(y) - wdeg.get(x) || x - y);
    const cats = {};
    for (const n of c) cats[qOfNode(g, n).cat] = (cats[qOfNode(g, n).cat] || 0) + 1;
    const topCats = Object.entries(cats).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).slice(0, 3);
    tendencies.push({
      id: `T${tendencies.length + 1}`, size: c.length, categories: Object.fromEntries(topCats),
      evidence: ranked.slice(0, N_EVIDENCE).map((n) => ({ ...item(g, n), internal_support: +wdeg.get(n).toFixed(2) })),
      all_qids: c.map((n) => qOfNode(g, n).qid).sort(),
    });
  }
  tensionPairs.sort((x, y) => y[2] - x[2]);
  const tensions = tensionPairs.slice(0, N_TENSION).map(([u, v, a], i) => ({ id: `C${i + 1}`, opposite_a1: +a.toFixed(3), a: item(g, u), b: item(g, v) }));
  const inTension = new Set(tensionPairs.flatMap(([u, v]) => [u, v]));
  const byCat = new Map();
  chosen.forEach((n, i) => {
    if (deg[i] > 0 || inTension.has(n)) return;
    const cat = qOfNode(g, n).cat;
    if (!byCat.has(cat)) byCat.set(cat, []);
    byCat.get(cat).push(item(g, n));
  });
  const unconfirmed = [...byCat].sort((a, b) => b[1].length - a[1].length).map(([cat, items]) => ({
    category: cat, count: items.length, total_in_category: chosen.filter((n) => qOfNode(g, n).cat === cat).length, items,
  }));
  return { n_answers: chosen.length, rules: { support_threshold: SUPPORT_T, tension: `opposite_a1 >= p95 (${g.oppT})`, min_cluster: MIN_CLUSTER },
    tendencies, tensions, unconfirmed };
}

export function allowedIds(profile) {
  const ids = new Set();
  for (const t of profile.tendencies) { t.evidence.forEach((e) => ids.add(e.qid)); t.all_qids.forEach((q) => ids.add(q)); }
  for (const c of profile.tensions) { ids.add(c.a.qid); ids.add(c.b.qid); }
  for (const u of profile.unconfirmed) u.items.forEach((i) => ids.add(i.qid));
  return ids;
}

// feedback.py의 judge: 피드백 노드가 주장 근거 노드들과 반대(opposite_a1 ≥ p95)인지, 함께 고르는지(support ≥ 0.5)
export function judgeFeedback(g, claims, fqid, fletter, answers) {
  const f = nodeOf(g, fqid, fletter), out = [];
  claims.forEach((c, i) => {
    if (c.evidence_ids.includes(fqid)) out.push([i, "moved", null]);
    const ev = c.evidence_ids.filter((q) => q in answers && q !== fqid && q in g.qIndex).map((q) => nodeOf(g, q, answers[q]));
    if (!ev.length) return;
    let a = 0, s = 0;
    for (const e of ev) { const v = g.nb[f].get(e); if (v) { s = Math.max(s, v[0]); a = Math.max(a, v[1]); } }
    if (a >= g.oppT) out.push([i, "conflict", a]);
    else if (s >= SUPPORT_T) out.push([i, "agree", s]);
  });
  return out;
}
