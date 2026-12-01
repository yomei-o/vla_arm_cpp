// AI（SigLIP 2 と行動の層）はここで動かす。ページはカメラ画像と指示を送り、つかむ点・置く点を受け取る。
// 指示は「決まった文の番号」か「自由な文」。自由な文のときは言葉側（約 100MB）を読み、
// 埋め込みの表（25.6 万語）は文に出たトークンの塊（1024 行ずつ）だけ取ってくる。
importScripts("vla.js");
let M = null, texts = null, temb = null, textReady = null;
const chunks = new Map();   // 埋め込みの塊の番号 → Uint8Array

async function fetchAll(url, onp) {
  const r = await fetch(url); if (!r.ok) throw new Error(url + " " + r.status);
  const rd = r.body.getReader(); const parts = []; let n = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; if (onp) onp(value.length); }
  const out = new Uint8Array(n); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}
function put(bytes, zero) {
  const p = M._malloc(bytes.length + (zero ? 1 : 0)); M.HEAPU8.set(bytes, p); if (zero) M.HEAPU8[p + bytes.length] = 0; return p;
}
function cat(a, b) { const w = new Uint8Array(a.length + b.length); w.set(a); w.set(b, a.length); return w; }

async function init() {
  M = await VlaModule();
  let got = 0; const TOTAL = 95461287;
  const bufs = await Promise.all(["model/s0.bin", "model/s1.bin"].map((u) => fetchAll(u, (k) => { got += k; postMessage({ type: "progress", got, total: TOTAL }); })));
  const w = cat(bufs[0], bufs[1]);
  let p = put(w); const ok = M._vla_load_weights(p, w.length); M._free(p);
  if (!ok) throw new Error("重みを読めません");
  const pj = new Uint8Array(await (await fetch("model/policy.json")).arrayBuffer());
  p = put(pj); const ok2 = M._vla_load_policy(p, pj.length); M._free(p);
  if (!ok2) throw new Error("行動の層を読めません");
  texts = await (await fetch("model/fixed.json")).json();
  temb = new Float32Array(await (await fetch("model/fixed.bin")).arrayBuffer());
  postMessage({ type: "ready", texts });
}

// 言葉側（自由な文のため）。最初に頼まれたときに読む
function loadText() {
  if (textReady) return textReady;
  textReady = (async () => {
    let got = 0; const TOTAL = 86551446 + 13718334;
    const onp = (k) => { got += k; postMessage({ type: "tprogress", got, total: TOTAL }); };
    const [a, b, tj, ent] = await Promise.all([fetchAll("model/tw0.bin", onp), fetchAll("model/tw1.bin", onp), fetchAll("model/tok.json", onp), fetchAll("model/html5_entities.txt")]);
    const w = cat(a, b); let p = put(w); const ok = M._vla_load_text_weights(p, w.length); M._free(p);
    if (!ok) throw new Error("言葉側の重みを読めません");
    const pj = put(tj), pe = put(ent); const ok2 = M._vla_load_tokenizer(pj, tj.length, pe, ent.length); M._free(pj); M._free(pe);
    if (!ok2) throw new Error("トークナイザを読めません");
    postMessage({ type: "tready" });
  })();
  return textReady;
}

// 自由な文 → 文のベクトルを C++ 側の g_text に置く
async function encodeText(s) {
  await loadText();
  const t0 = performance.now();
  const sp = put(new TextEncoder().encode(s), true);
  const ids = JSON.parse(M.UTF8ToString(M._vla_tokenize(sp))); M._free(sp);
  const need = [...new Set(ids.map((i) => i >> 10))].filter((c) => !chunks.has(c));
  await Promise.all(need.map(async (c) => { chunks.set(c, await fetchAll(`model/emb/e${String(c).padStart(3, "0")}.bin`)); }));
  const t1 = performance.now();
  const rows = M._vla_rows_buf() >> 2;
  ids.forEach((id, i) => {
    const ch = chunks.get(id >> 10), o = (id & 1023) * 772;
    const sc = new DataView(ch.buffer, ch.byteOffset + o, 4).getFloat32(0, true);
    const q = new Int8Array(ch.buffer, ch.byteOffset + o + 4, 768);
    for (let d = 0; d < 768; d++) M.HEAPF32[rows + i * 768 + d] = q[d] * sc;
  });
  M._vla_encode_rows();
  return { ntok: ids.filter((x) => x !== 0).length, fetched: need.length, ms_fetch: t1 - t0, ms_read: performance.now() - t1 };
}

// rgb: 256×256×3 のカメラ画像
function observeAct(rgb) {
  const t0 = performance.now();
  const p = put(rgb); M._vla_observe(p); M._free(p);
  const t1 = performance.now();
  const r = JSON.parse(M.UTF8ToString(M._vla_act()));
  r.ms_see = t1 - t0; r.ms_act = performance.now() - t1;
  return r;
}

onmessage = async (e) => {
  const d = e.data;
  try {
    if (d.type === "init") await init();
    else if (d.type === "loadtext") await loadText();
    else if (d.type === "act") {
      const buf = M._vla_text_buf() >> 2; M.HEAPF32.set(temb.subarray(d.text * 768, d.text * 768 + 768), buf);
      postMessage({ type: "act", ...observeAct(d.rgb) });
    } else if (d.type === "say") {
      const info = await encodeText(d.text);
      postMessage({ type: "act", ...observeAct(d.rgb), ...info });
    }
  } catch (err) { postMessage({ type: "error", msg: String(err) }); }
};
