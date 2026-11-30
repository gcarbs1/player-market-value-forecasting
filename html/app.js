/* Previsão do valor de mercado: interface.
   Os dados chegam por html/data/sale_data.js e sale_series.js; o motor (html/engine.js) monta as variáveis de cada
   data elegível da carreira e percorre as árvores do LightGBM. A página estima o valor de venda para qualquer clube
   das 16 ligas ou um clube médio de cada liga, sempre só com o que se sabia até cada data. */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const css = getComputedStyle(document.documentElement);
  const C = Object.fromEntries(["bg", "surface", "text", "muted", "faint", "grid", "rule", "accent", "cool"]
    .map((k) => [k, css.getPropertyValue("--" + k).trim()]));
  const MONO = css.getPropertyValue("--mono").trim();
  const MONTHS = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"];
  const POSITIONS = ["Atacante", "Defensor", "Meio-campista"];
  const MONTH_DAYS = 30.4375, LADDER_CLUBS = 12;
  const COVER_PLAYER = 937958, COVER_BUYERS = [281];
  const pad = () => innerWidth < 600 ? { left: 46, right: 58 } : { left: 50, right: 96 };

  let eng, M, BUYERS = [], buyerByKey = new Map(), INDEX = [];
  let P = null, NOW = null;
  const state = { buyer: null, mode: "club", hoverDay: null, hoverSale: null, keepBuyer: false };
  const cache = new Map();

  // Formatação
  const dayToDate = (d) => SaleEngine.dayToDate(d);
  const dayUTC = (y, m, d) => Math.round((Date.UTC(y, m, d) - SaleEngine.EPOCH) / SaleEngine.DAY);
  const fmtDate = (d) => { const t = dayToDate(d); return `${t.getUTCDate()} ${MONTHS[t.getUTCMonth()]} ${t.getUTCFullYear()}`; };
  const fmtMonth = (d) => { const t = dayToDate(d); return `${MONTHS[t.getUTCMonth()]} ${t.getUTCFullYear()}`; };
  const comma = (s) => s.replace(".", ",");
  const fmtM = (v) => !isFinite(v) ? "—" : "€" + (v >= 10 ? Math.round(v).toString() : comma(v.toFixed(1))) + " mi";
  const int = (n) => Math.round(n).toLocaleString("pt-BR");
  const norm = (s) => s.normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase();
  const hexA = (hex, a) => { const n = parseInt(hex.slice(1), 16); return `rgba(${n >> 16 & 255},${n >> 8 & 255},${n & 255},${a})`; };
  const SHORT_NAMES = { "Brighton & Hove Albion": "Brighton", "AFC Bournemouth": "Bournemouth", "Wolverhampton Wanderers": "Wolves", "Nottingham Forest": "Nott. Forest", "Tottenham Hotspur": "Tottenham", "West Ham United": "West Ham", "Borussia Mönchengladbach": "Gladbach", "Eintracht Frankfurt": "Frankfurt", "Olympique de Marseille": "Marseille", "Olympique Lyon": "Lyon", "Athletic Bilbao": "Athletic", "Feyenoord Rotterdam": "Feyenoord", "Club Athletico Paranaense": "Athletico-PR", "Clube Atlético Mineiro": "Atlético-MG" };
  const shortName = (n) => SHORT_NAMES[n] || n.replace(/^(FC|AFC|SC|AS|SS|US|RC|CD|SD|UD|SV|VfL|VfB|TSG|1\. FC|SL|SE|CR) /, "").replace(/ (FC|CF|AC|SC)$/, "");
  const clubName = (id) => shortName((id != null && M.names[id]) || "outro clube");
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

  // Cálculo
  const valueOf = (side, b) => Math.exp(eng.predict(eng.withBuyer(side, eng.buyerSide(b, side.day)), side.base)) / 1e6;
  function preparePlayer(p) {
    const days = eng.readDays(p), sides = days.map((d) => eng.playerSide(p, d));
    // Pontos da linha: as leituras após cada jogo e as datas das vendas reais.
    const points = days.map((day, i) => ({ day, side: sides[i], sale: false }));
    const end = days[days.length - 1] + 4;
    for (const day of new Set(p.sales.map((s) => s[0]))) {
      if (day <= end && eng.eligible(p, day) && !days.includes(day)) points.push({ day, side: eng.playerSide(p, day), sale: true });
    }
    points.sort((a, b) => a.day - b.day);
    return { p, days, points, pointDays: points.map((q) => q.day), last: sides[sides.length - 1] };
  }
  const buyerText = (b) => b.kind === "league" ? `um clube médio da ${b.name}` : b.name;
  const ownerId = () => P.last.seller;
  const isOwner = (b) => b.kind === "club" && b.id === ownerId();
  function curve(b) {
    const key = P.p.id + "|" + b.key;
    if (!cache.has(key)) cache.set(key, P.points.map((q) => valueOf(q.side, b)));
    return cache.get(key);
  }
  function todayValue(b) {
    const key = P.p.id + "|" + b.key + "|hoje";
    if (!cache.has(key)) cache.set(key, valueOf(P.last, b));
    return cache.get(key);
  }
  function compute() { NOW = { value: todayValue(state.buyer), band: eng.band(P.last.base) }; }
  // Estimativas na data de uma venda real: para o clube que comprou (null se ele não estiver nas tabelas) e para o destino escolhido.
  function saleEstimate(s) {
    if (!eng.eligible(P.p, s[0])) return null;
    const side = eng.playerSide(P.p, s[0]), known = s[3] >= 0 && M.names[s[3]];
    return { real: known ? valueOf(side, { kind: "club", id: s[3] }) : null, chosen: valueOf(side, state.buyer),
      same: state.buyer.kind === "club" && state.buyer.id === s[3] };
  }

  // Desenho
  function setup(cv, height) {
    const w = cv.clientWidth, dpr = Math.min(window.devicePixelRatio || 1, 2);
    cv.width = Math.round(w * dpr); cv.height = Math.round(height * dpr); cv.style.height = height + "px";
    const g = cv.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, height);
    return { g, w, h: height };
  }
  function timeFrame(cv) {
    const P_ = pad(), x0 = P_.left, x1 = Math.max(x0 + 40, cv.clientWidth - P_.right);
    const a = P.days[0] - 10, b = P.last.day + 4;
    return { x0, x1, a, b, x: (d) => x0 + (d - a) / (b - a) * (x1 - x0), inv: (px) => a + (px - x0) / (x1 - x0) * (b - a) };
  }
  function timeAxis(g, ts, yBase, yTop) {
    g.font = `400 11px ${MONO}`; g.textAlign = "center"; g.textBaseline = "top";
    const perMonth = (ts.x1 - ts.x0) / ((ts.b - ts.a) / MONTH_DAYS), every = [3, 6, 12, 24, 48].find((m) => m * perMonth >= 64) || 48;
    const start = dayToDate(ts.a);
    for (let m = 0; ; m += every) {
      const t = dayUTC(start.getUTCFullYear(), m, 1);
      if (t > ts.b) break;
      if (t < ts.a) continue;
      const px = Math.round(ts.x(t)) + .5;
      g.strokeStyle = C.grid; g.lineWidth = 1; g.beginPath(); g.moveTo(px, yTop); g.lineTo(px, yBase); g.stroke();
      g.fillStyle = C.faint; g.fillText(every >= 12 ? String(dayToDate(t).getUTCFullYear()) : fmtMonth(t), px, yBase + 8);
    }
    g.strokeStyle = C.rule; g.beginPath(); g.moveTo(ts.x0, yBase + .5); g.lineTo(ts.x1, yBase + .5); g.stroke();
  }
  const niceStep = (raw) => { const e = 10 ** Math.floor(Math.log10(raw)), f = raw / e; return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * e; };
  const nearest = (arr, d) => { let lo = 0, hi = arr.length - 1; while (hi - lo > 1) { const m = (lo + hi) >> 1; if (arr[m] < d) lo = m; else hi = m; } return Math.abs(arr[lo] - d) <= Math.abs(arr[hi] - d) ? lo : hi; };
  const path = (g, pts) => { g.beginPath(); pts.forEach(([x, y], i) => i ? g.lineTo(x, y) : g.moveTo(x, y)); };
  function dot(g, x, y, r, fill) { g.beginPath(); g.arc(x, y, r + 2.5, 0, 7); g.fillStyle = C.bg; g.fill(); g.beginPath(); g.arc(x, y, r, 0, 7); g.fillStyle = fill; g.fill(); }
  function label(g, text, x, y, color) {
    g.font = `500 12px ${MONO}`; g.textAlign = "left"; g.textBaseline = "middle";
    const w = g.measureText(text).width;
    g.fillStyle = hexA(C.bg, .9); g.fillRect(x - 3, y - 9, w + 6, 18);
    g.fillStyle = color; g.fillText(text, x, y);
  }

  // Valor após cada jogo para o destino escolhido
  let focusGeom = null;
  function drawFocus() {
    const cv = $("focus"), H = cv.clientWidth < 560 ? 260 : 320, { g, h } = setup(cv, H);
    const ts = timeFrame(cv), yTop = 16, yBase = h - 26;
    const v = curve(state.buyer), bands = P.points.map((q) => eng.band(q.side.base));
    const sales = P.p.sales.filter((s) => s[0] >= ts.a && s[0] <= ts.b), ests = sales.map(saleEstimate);
    let vmax = Math.max(...v.map((x, i) => x * bands[i][1]), NOW.value * NOW.band[1]);
    sales.forEach((s, k) => { vmax = Math.max(vmax, s[1], (ests[k] && ests[k].real) || 0); });
    const step = niceStep(vmax / 4); vmax = Math.ceil(vmax * 1.02 / step) * step;
    const y = (val) => yBase - val / vmax * (yBase - yTop);
    g.font = `400 11px ${MONO}`; g.textAlign = "right"; g.textBaseline = "middle";
    for (let t = 0; t <= vmax + 1e-9; t += step) {
      g.strokeStyle = C.grid; g.beginPath(); g.moveTo(ts.x0, Math.round(y(t)) + .5); g.lineTo(ts.x1, Math.round(y(t)) + .5); g.stroke();
      g.fillStyle = C.faint; g.fillText(int(t), ts.x0 - 10, y(t));
    }
    timeAxis(g, ts, yBase, yTop);
    const xs = P.pointDays.map((d) => ts.x(d));
    path(g, [...xs.map((x, i) => [x, y(v[i] * bands[i][1])]), ...xs.map((x, i) => [x, y(v[i] * bands[i][0])]).reverse()]);
    g.closePath(); g.fillStyle = hexA(C.accent, .12); g.fill();
    g.lineJoin = "round"; g.lineCap = "round"; g.strokeStyle = C.accent; g.lineWidth = 1.7;
    path(g, xs.map((x, i) => [x, y(v[i])])); g.stroke();
    const hs = sales.indexOf(state.hoverSale), he = hs >= 0 ? ests[hs] : null;
    if (he) {
      const sx = ts.x(sales[hs][0]), ey = y(he.real != null ? he.real : he.chosen);
      g.strokeStyle = C.text; g.lineWidth = 1; g.setLineDash([2, 3]); path(g, [[sx, y(sales[hs][1])], [sx, ey]]); g.stroke(); g.setLineDash([]);
      dot(g, sx, ey, 4.5, C.accent);
    }
    for (const s of sales) {
      const sx = ts.x(s[0]), sy = y(s[1]);
      g.save(); g.translate(sx, sy); g.rotate(Math.PI / 4); g.fillStyle = C.bg; g.fillRect(-5, -5, 10, 10);
      g.strokeStyle = C.text; g.lineWidth = 1.3; g.strokeRect(-4, -4, 8, 8); g.restore();
    }
    const tx = ts.x(P.last.day), ty = y(NOW.value);
    dot(g, tx, ty, 5.5, C.accent);
    label(g, fmtM(NOW.value), tx + 12, ty, C.accent);
    if (state.hoverDay != null) {
      const px = Math.round(ts.x(state.hoverDay)) + .5;
      g.strokeStyle = hexA(C.text, .35); g.lineWidth = 1; g.setLineDash([2, 3]);
      g.beginPath(); g.moveTo(px, yTop); g.lineTo(px, yBase); g.stroke(); g.setLineDash([]);
    }
    focusGeom = { ts, y, sales, ests };
  }

  // Lista de destinos
  function ladderRows() {
    if (state.mode === "league") return BUYERS.filter((b) => b.kind === "league").map((b) => ({ b, v: todayValue(b) })).sort((a, b) => b.v - a.v);
    const clubs = BUYERS.filter((b) => b.kind === "club" && !isOwner(b)).map((b) => ({ b, v: todayValue(b) })).sort((a, b) => b.v - a.v);
    const top = clubs.slice(0, LADDER_CLUBS);
    if (state.buyer.kind === "club" && !top.some((r) => r.b.key === state.buyer.key)) {
      top.push({ b: state.buyer, v: todayValue(state.buyer), extra: clubs.findIndex((r) => r.b.key === state.buyer.key) + 1 });
    }
    return top;
  }
  function renderLadder() {
    const rows = ladderRows(), [lo, hi] = NOW.band;
    let vmax = Math.max(...rows.map((r) => r.v * hi));
    const step = niceStep(vmax / 4); vmax = Math.ceil(vmax / step) * step;
    const at = (v) => (v / vmax * 100).toFixed(2) + "%";
    let html = rows.map((r) => {
      const on = r.b.key === state.buyer.key, name = r.b.name;
      const sub = r.b.kind === "league" ? "" : (r.extra > 0 ? `${r.extra}º · ` : "") + (M.leagues[r.b.league] || r.b.league);
      return `<button type="button" class="rung" role="listitem" data-key="${r.b.key}" aria-current="${on}"><span class="rung__name">${esc(name)}${isOwner(r.b) ? " (atual)" : ""}${sub ? `<small>${esc(sub)}</small>` : ""}</span>` +
        `<span class="rung__track"><span class="rung__band" style="left:${at(r.v * lo)};width:calc(${at(r.v * hi)} - ${at(r.v * lo)})"></span><span class="rung__dot" style="left:${at(r.v)}"></span></span>` +
        `<span class="rung__v">${fmtM(r.v)}</span></button>`;
    }).join("");
    const ticks = []; for (let t = 0; t <= vmax + 1e-9; t += step) ticks.push(`<i style="left:${at(t)}">${int(t)}</i>`);
    html += `<div class="ladder__axis" aria-hidden="true"><span></span><span>${ticks.join("")}</span><span></span></div>`;
    $("ladder").innerHTML = html;
  }

  // Textos
  function renderReadout() {
    const p = P.p, b = state.buyer, [lo, hi] = NOW.band;
    const age = Math.floor((P.last.day - p.born) / 365.25), cu = P.last.contractUntil, mv = eng.marketValue(p, P.last.day);
    $("r-player").textContent = p.name;
    const facts = [esc(`${POSITIONS[p.pos]}, ${age} anos`), esc(clubName(ownerId())),
      esc(cu ? `Contrato até ${fmtMonth(cu)}` : "Contrato desconhecido"), `Valor de mercado <b>${fmtM(mv)}</b>`];
    $("r-facts").innerHTML = facts.map((f) => `<li>${f}</li>`).join("");
    $("r-buyer").textContent = buyerText(b) + (isOwner(b) ? " (clube atual)" : "");
    $("focus-title").textContent = `Valor estimado para ${buyerText(b)} após cada jogo, € milhões`;
    $("r-value").textContent = fmtM(NOW.value);
    $("r-band").textContent = `Faixa de 50%: ${fmtM(NOW.value * lo)} a ${fmtM(NOW.value * hi)}`;
    $("buyer-q").placeholder = b.name;
    $("player-q").placeholder = p.name;
  }

  // Capa: a curva de valor de um jogador para um destino, com eixos sem valores.
  let COVER = null;
  function pickCover() {
    const p = eng.byId.get(COVER_PLAYER) || eng.players[0];
    const days = eng.readDays(p), sides = days.map((d) => eng.playerSide(p, d));
    const lines = COVER_BUYERS.map((id) => sides.map((s) => valueOf(s, { kind: "club", id })));
    COVER = { days, lines };
  }
  function drawCover() {
    const cv = $("cover"); if (!cv || !COVER || !cv.clientWidth) return;
    const text = document.querySelector(".hero__text"), W = cv.clientWidth;
    const H = Math.round(innerWidth > 760 && text ? Math.max(260, Math.min(460, text.offsetHeight)) : Math.min(380, Math.max(220, W * .62)));
    const { g } = setup(cv, H);
    const x0 = 28, x1 = W - 10, y0 = H - 28, y1 = 14;
    const { days, lines } = COVER, vmax = Math.max(...lines.flat()) * 1.08;
    const X = (d) => x0 + (d - days[0]) / (days[days.length - 1] - days[0]) * (x1 - x0 - 10);
    const Y = (v) => y0 - v / vmax * (y0 - y1 - 10);
    g.strokeStyle = hexA(C.text, .55); g.lineWidth = 1.2;
    g.beginPath(); g.moveTo(x0, y1); g.lineTo(x0, y0); g.lineTo(x1, y0); g.stroke();
    g.beginPath(); g.moveTo(x0 - 4, y1 + 7); g.lineTo(x0, y1); g.lineTo(x0 + 4, y1 + 7); g.stroke();
    g.beginPath(); g.moveTo(x1 - 7, y0 - 4); g.lineTo(x1, y0); g.lineTo(x1 - 7, y0 + 4); g.stroke();
    g.font = `400 11px ${MONO}`; g.fillStyle = C.faint; g.textBaseline = "top"; g.textAlign = "right"; g.fillText("tempo", x1, y0 + 8);
    g.save(); g.translate(x0 - 14, y1); g.rotate(-Math.PI / 2); g.textAlign = "right"; g.textBaseline = "middle"; g.fillText("valor estimado", 0, 0); g.restore();
    g.strokeStyle = C.accent; g.lineWidth = 2; g.lineJoin = "round";
    path(g, days.map((d, i) => [X(d), Y(lines[0][i])])); g.stroke();
    dot(g, X(days[days.length - 1]), Y(lines[0][lines[0].length - 1]), 3.5, C.accent);
  }
  function drawAll() { drawCover(); if (P) drawFocus(); }
  function refresh() { compute(); renderReadout(); renderLadder(); drawAll(); }

  function selectPlayer(id) {
    const p = eng.byId.get(id); if (!p) return;
    P = preparePlayer(p);
    if (!P.days.length) return;
    document.querySelector(".board").hidden = false;
    document.querySelector(".buyers").hidden = false;
    $("board-foot").hidden = true;
    if (!state.buyer || isOwner(state.buyer) || !state.keepBuyer) {
      state.buyer = BUYERS.filter((b) => b.kind === "club" && !isOwner(b)).map((b) => ({ b, v: todayValue(b) })).sort((a, b) => b.v - a.v)[0].b;
    }
    if (state.buyer.kind !== state.mode) setMode(state.buyer.kind, false);
    refresh();
  }
  function setBuyer(key) {
    state.buyer = buyerByKey.get(key); state.keepBuyer = true;
    if (state.buyer.kind !== state.mode) setMode(state.buyer.kind, false);
    if (!P) { $("buyer-q").placeholder = state.buyer.name; return; }
    refresh();
  }
  function setMode(mode, redraw = true) {
    state.mode = mode;
    $("mode-club").setAttribute("aria-pressed", mode === "club"); $("mode-league").setAttribute("aria-pressed", mode === "league");
    $("league-note").hidden = mode !== "league";
    if (redraw && P) renderLadder();
  }

  // Busca com teclado
  function combo(inputId, listId, search, pick) {
    const input = $(inputId), list = $(listId);
    let items = [], active = 0;
    const close = () => { list.hidden = true; input.setAttribute("aria-expanded", "false"); };
    const render = () => {
      list.innerHTML = items.length ? items.map((it, i) => `<button type="button" class="option" role="option" id="${listId}-${i}" aria-selected="${i === active}" data-i="${i}"><span>${esc(it.title)}<small>${esc(it.detail)}</small></span><span class="tag">${esc(it.tag || "")}</span></button>`).join("")
        : `<div class="option option--empty">Nenhum resultado para esta busca.</div>`;
      list.hidden = false; input.setAttribute("aria-expanded", "true");
      if (items.length) input.setAttribute("aria-activedescendant", `${listId}-${active}`);
    };
    const choose = (it) => { pick(it); input.value = ""; close(); input.blur(); };
    input.addEventListener("input", () => { const q = norm(input.value.trim()); if (!q) { close(); return; } items = search(q).slice(0, 12); active = 0; render(); });
    input.addEventListener("focus", () => { if (input.value.trim()) render(); });
    input.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") { close(); return; }
      if (list.hidden) return;
      if (ev.key === "ArrowDown") { active = Math.min(active + 1, items.length - 1); render(); ev.preventDefault(); }
      else if (ev.key === "ArrowUp") { active = Math.max(active - 1, 0); render(); ev.preventDefault(); }
      else if (ev.key === "Enter" && items[active]) { ev.preventDefault(); choose(items[active]); }
    });
    list.addEventListener("mousedown", (ev) => ev.preventDefault());
    list.addEventListener("click", (ev) => { const b = ev.target.closest(".option[data-i]"); if (b) choose(items[+b.dataset.i]); });
    input.addEventListener("blur", () => setTimeout(close, 120));
  }

  // Dicas
  const tip = $("tip");
  function showTip(html, ev) {
    tip.innerHTML = html; tip.hidden = false;
    const r = tip.getBoundingClientRect();
    let x = ev.clientX + 16, y = ev.clientY - r.height - 12;
    if (x + r.width > innerWidth - 8) x = ev.clientX - r.width - 16;
    if (y < 8) y = ev.clientY + 16;
    tip.style.left = x + "px"; tip.style.top = y + "px";
  }
  const hideTip = () => { tip.hidden = true; };
  const focus = $("focus");
  focus.addEventListener("pointermove", (ev) => {
    if (!P || !focusGeom) return;
    const g = focusGeom, r = focus.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
    const s = g.sales.find((q) => Math.abs(g.ts.x(q[0]) - mx) < 9 && Math.abs(g.y(q[1]) - my) < 9);
    state.hoverSale = s || null;
    const row = (text, value) => `<br>${text}: <span class="mono accent">${fmtM(value)}</span>`;
    if (s) {
      state.hoverDay = null; drawFocus();
      const est = g.ests[g.sales.indexOf(s)], to = s[3] >= 0 ? clubName(s[3]) : "outro clube";
      const estText = !est ? `<br><span class="muted">Sem estimativa: o jogador ainda não tinha valor de mercado na janela.</span>`
        : (est.real != null ? row(`Estimado para ${esc(to)}`, est.real) : "") +
          (est.real != null && est.same ? "" : row(`Estimado para ${esc(buyerText(state.buyer))}`, est.chosen));
      showTip(`<b>Venda real</b><br>${esc(clubName(s[2]))} → ${esc(to)}<br><span class="muted">${fmtDate(s[0])}</span>` +
        `<br>Valor pago: <span class="mono">${fmtM(s[1])}</span>${estText}`, ev);
      return;
    }
    const d = g.ts.inv(mx);
    if (mx < g.ts.x0 || mx > g.ts.x1) { state.hoverDay = null; drawFocus(); hideTip(); return; }
    const i = nearest(P.pointDays, d), q = P.points[i];
    state.hoverDay = q.day; drawFocus();
    showTip(`<span class="muted">${fmtDate(q.sale ? q.day : q.day - 1)}${q.sale ? " (data da venda)" : ""}</span><br><b class="mono">${fmtM(curve(state.buyer)[i])}</b>` +
      `<br><span class="muted">De ${esc(clubName(q.side.seller))} para ${esc(buyerText(state.buyer))}</span>`, ev);
  });
  focus.addEventListener("pointerleave", () => { state.hoverDay = state.hoverSale = null; hideTip(); if (P) drawFocus(); });

  $("ladder").addEventListener("click", (ev) => { const b = ev.target.closest(".rung"); if (b) setBuyer(b.dataset.key); });
  $("mode-club").addEventListener("click", () => setMode("club"));
  $("mode-league").addEventListener("click", () => setMode("league"));
  addEventListener("keydown", (ev) => { if (ev.key === "Escape") hideTip(); });
  let pending = 0;
  new ResizeObserver(() => { cancelAnimationFrame(pending); pending = requestAnimationFrame(drawAll); }).observe(document.body);

  async function boot() {
    const bin = Uint8Array.from(atob(window.SALE_SERIES), (ch) => ch.charCodeAt(0));
    const raw = new Uint8Array(await new Response(new Blob([bin]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
    eng = SaleEngine.create(window.SALE_DATA, raw);
    M = eng.meta;
    BUYERS = M.buyers.map((b) => ({ key: "c" + b.id, kind: "club", id: b.id, name: shortName(b.name), league: b.league }))
      .concat(M.league_order.map((code) => ({ key: "l" + code, kind: "league", code, name: M.leagues[code] })));
    buyerByKey = new Map(BUYERS.map((b) => [b.key, b]));
    const gen = M.generated;
    INDEX = eng.players.map((p) => { const own = eng.owner(p, gen); return { p, key: norm(p.name), club: own ? clubName(own[1]) : "—", age: Math.floor((gen - p.born) / 365.25) }; });
    combo("player-q", "player-results",
      (q) => INDEX.filter((r) => r.key.includes(q) || norm(r.club).includes(q))
        .sort((a, b) => (b.key.startsWith(q) - a.key.startsWith(q)) || (b.key.includes(q) - a.key.includes(q)) || a.key.length - b.key.length)
        .map((r) => ({ title: r.p.name, detail: `${r.club} · ${POSITIONS[r.p.pos]} · ${r.age} anos`, id: r.p.id })),
      (it) => selectPlayer(it.id));
    combo("buyer-q", "buyer-results",
      (q) => BUYERS.filter((b) => norm(b.name).includes(q) || (b.kind === "club" && norm(M.leagues[b.league] || "").includes(q)))
        .sort((a, b) => (norm(b.name).startsWith(q) - norm(a.name).startsWith(q)) || a.name.length - b.name.length)
        .map((b) => ({ title: b.name, detail: b.kind === "league" ? "Clube médio da liga" : (M.leagues[b.league] || b.league), tag: b.kind === "league" ? "Liga" : "Clube", key: b.key })),
      (it) => setBuyer(it.key));

    const A = M.accuracy;
    $("footnote").textContent = `${M.model.label} sobre os ${M.model.window} (minutos jogados, pontos da equipe e valor de mercado) e 10 variáveis da venda · ` +
      `erro percentual mediano de ${int(A.median_ape * 100)}% em validação cruzada por jogador · ${int(M.n_sales)} vendas de jogadores dos elencos de 16 ligas.`;
    $("board-foot").textContent = "Escolha um jogador para ver o valor estimado de venda.";
    pickCover();

    drawAll();
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(drawAll);
  }
  boot().catch((e) => { $("board-foot").textContent = "Não foi possível carregar os dados neste navegador. Use uma versão recente do Chrome, Safari ou Firefox."; console.error(e); });
})();
