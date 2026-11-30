/* Motor do explorável: reproduz no navegador as variáveis de src/features.py numa data qualquer e percorre
   as árvores do LightGBM exportadas pelo notebook 06. Os dias contam desde 1990-01-01. Uma leitura só existe quando é
   elegível: o jogador já tinha valor de mercado publicado antes do primeiro jogo da janela − 30 dias. */
(function (root) {
  "use strict";
  const EPOCH = Date.UTC(1990, 0, 1), DAY = 864e5;

  // Índice do último elemento com arr[i] < d, ou −1.
  function lastBefore(arr, d, lo = 0, hi = arr.length) {
    while (lo < hi) { const m = (lo + hi) >> 1; if (arr[m] < d) lo = m + 1; else hi = m; }
    return lo - 1;
  }
  const asOf = (table, d) => { if (!table) return NaN; const i = lastBefore(table[0], d); return i < 0 ? NaN : table[1][i]; };
  const dayToDate = (d) => new Date(EPOCH + d * DAY);
  function marketTime(d) {
    const t = dayToDate(d), y = t.getUTCFullYear();
    return y + Math.round((t - Date.UTC(y, 0, 1)) / DAY) / 365.25;
  }

  function create(blob, bytes) {
    const M = blob.meta, total = M.total, LAG = M.mv_lag, WIN = M.window;
    // Pacote binário dos jogos: um vetor por campo, na ordem de meta.pack ([nome, tipo, escala, ausente]).
    const TYPES = { uint8: Uint8Array, int8: Int8Array, uint16: Uint16Array, int16: Int16Array, float32: Float32Array };
    const cols = {};
    let off = 0;
    for (const [name, type, scale] of M.pack) {
      const Ctor = TYPES[type], n = total * Ctor.BYTES_PER_ELEMENT;
      cols[name] = { raw: new Ctor(bytes.buffer.slice(bytes.byteOffset + off, bytes.byteOffset + off + n)), scale };
      off += n;
    }
    // Depois dos jogos: as tabelas de valor dos elencos e das ligas, cada uma com os dias (diferença para o anterior, uint16) e os
    // valores (float32) de todas as chaves; blob.table_index dá o início e o tamanho de cada chave.
    for (const [name, n] of M.tables) {
      const days = new Uint16Array(bytes.buffer.slice(bytes.byteOffset + off, bytes.byteOffset + off + 2 * n)); off += 2 * n;
      const values = new Float32Array(bytes.buffer.slice(bytes.byteOffset + off, bytes.byteOffset + off + 4 * n)); off += 4 * n;
      const table = {};
      for (const [key, [start, len]] of Object.entries(blob.table_index[name])) {
        const d = new Int32Array(len); let acc = 0;
        for (let k = 0; k < len; k++) { acc += days[start + k]; d[k] = acc; }
        table[key] = [d, values.subarray(start, start + len)];
      }
      blob[name] = table;
    }
    const players = blob.players, byId = new Map(players.map((p) => [p.id, p]));
    // Dias guardados como diferença para o jogo anterior do mesmo jogador.
    const mday = new Int32Array(total);
    for (const p of players) { let acc = 0; for (let i = p.o; i < p.o + p.n; i++) { acc += cols.day.raw[i]; mday[i] = acc; } }
    const minutes = (i) => cols.minutes.raw[i] / cols.minutes.scale, points = (i) => cols.team_points.raw[i];
    const F = M.features, fIndex = Object.fromEntries(F.map((f, i) => [f, i])), trees = blob.trees;

    function matches(p) {
      const out = [];
      for (let i = p.o; i < p.o + p.n; i++) out.push({ day: mday[i], entered: cols.entered.raw[i], minutes: minutes(i), points: points(i) });
      return out;
    }
    function owner(p, d) { const i = lastBefore(p.own.map((r) => r[0]), d); return i < 0 ? null : p.own[i]; }
    // Log do último valor de mercado publicado antes de `cut` (NaN sem avaliação).
    const mvBefore = (p, cut) => { const i = lastBefore(p.mv[0], cut); return i < 0 ? NaN : p.mv[1][i]; };
    const marketValue = (p, d) => Math.exp(mvBefore(p, d - LAG)) / 1e6;
    const count = (list, d) => lastBefore(list, d) + 1;
    // Índice, no pacote, do primeiro jogo com dia >= d (os jogos anteriores a d terminam nele).
    const endOf = (p, d) => lastBefore(mday, d, p.o, p.o + p.n) + 1;

    function eligible(p, d) {
      const end = endOf(p, d), first = end - WIN;
      return first >= p.o && p.mv[0].length > 0 && p.mv[0][0] < mday[first] - LAG;
    }
    // Datas de leitura: o dia seguinte a cada jogo com a janela completa, só as elegíveis.
    function readDays(p) {
      const out = [];
      for (let i = p.o + WIN - 1; i < p.o + p.n; i++) {
        const d = mday[i] + 1;
        if (out[out.length - 1] !== d && eligible(p, d)) out.push(d);
      }
      return out;
    }

    // Média, desvio, primeiro e último valor e inclinação de cada canal nos jogos da janela (features.summaries).
    const round6 = (v) => Math.round(v * 1e6) / 1e6;
    function summaries(p, d, x) {
      const end = endOf(p, d), center = (WIN - 1) / 2;
      const channel = { minutes, team_points: points, mv: (i) => mvBefore(p, mday[i] - LAG) };
      for (const [c, get] of Object.entries(channel)) {
        const v = Array.from({ length: WIN }, (_, k) => get(end - WIN + k));
        const mean = v.reduce((a, b) => a + b, 0) / WIN;
        const std = Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / WIN);
        let cov = 0, vr = 0;
        v.forEach((val, k) => { cov += (k - center) * (val - mean); vr += (k - center) ** 2; });
        x[fIndex[`${c}__mean`]] = round6(mean); x[fIndex[`${c}__std`]] = round6(std);
        x[fIndex[`${c}__first`]] = v[0]; x[fIndex[`${c}__last`]] = v[WIN - 1]; x[fIndex[`${c}__slope`]] = round6(cov / vr);
      }
    }
    // log(1 + valor) no corte: o último degrau antes dele; 0 sem degrau anterior, NaN sem tabela.
    function stepAt(table, cut) {
      if (!table) return NaN;
      const i = lastBefore(table[0], cut); return i < 0 ? 0 : table[1][i];
    }
    const squadAt = (club, cut) => stepAt(blob.squad[club], cut);
    // Liga do clube na data (índice em blob.league): a do último período iniciado antes dela e ainda não encerrado.
    function leagueOf(club, d) {
      const t = blob.club_league[club]; if (!t) return null;
      const i = lastBefore(t[0], d); return i < 0 || d > t[1][i] ? null : t[2][i];
    }
    const leagueAt = (club, cut) => stepAt(blob.league[leagueOf(club, cut)], cut);

    // Variáveis do lado do jogador numa data.
    function playerSide(p, d) {
      const x = new Float64Array(F.length).fill(NaN);
      x[fIndex.age] = (d - p.born) / 365.25;
      x[fIndex.position_group] = p.pos;
      x[fIndex.market_time] = marketTime(d);
      const row = owner(p, d);
      let seller = null, contractUntil = null;
      if (row) {
        seller = row[1]; contractUntil = row[2];
        const left = row[2] == null ? NaN : row[2] - d;
        x[fIndex.log_contract_days_known] = left > 0 ? Math.log1p(left) : NaN;
      }
      x[fIndex.call_ups] = count(p.calls, d);
      x[fIndex.call_ups_365] = count(p.calls, d) - count(p.calls, d - 365);
      x[fIndex.seller_squad_mv] = squadAt(seller, d - LAG);
      x[fIndex.seller_league_mv] = leagueAt(seller, d - LAG);
      summaries(p, d, x);
      return { x, seller, contractUntil, day: d, base: mvBefore(p, d - LAG) };
    }
    // Comprador: {kind: "club", id} ou {kind: "league", code} (um clube médio da liga).
    function buyerSide(b, d) {
      if (b.kind === "league") return [asOf(blob.league_squad[b.code], d), stepAt(blob.league[M.league_index[b.code]], d - LAG)];
      return [squadAt(b.id, d - LAG), leagueAt(b.id, d - LAG)];
    }
    function withBuyer(side, b) {
      const x = side.x.slice();
      x[fIndex.buyer_squad_mv] = b[0]; x[fIndex.buyer_league_mv] = b[1];
      return x;
    }

    function nextNode(tr, i, x) {
      const f = tr[0], t = tr[1], dd = tr[2], l = tr[3], r = tr[4];
      let fv = x[f[i]];
      const flags = dd[i], mt = (flags >> 1) & 3;
      if (flags & 8) {
        let k;
        if (Number.isNaN(fv)) { if (mt === 2) return r[i]; k = 0; } else { k = Math.trunc(fv); if (k < 0) return r[i]; }
        return Math.floor(t[i] / 2 ** k) % 2 === 1 ? l[i] : r[i];
      }
      if (Number.isNaN(fv) && mt !== 2) fv = 0;
      if ((mt === 1 && Math.abs(fv) <= 1e-35) || (mt === 2 && Number.isNaN(fv))) return (flags & 1) ? l[i] : r[i];
      return fv <= t[i] ? l[i] : r[i];
    }
    // Log do valor pago: as árvores preveem a razão ao valor de mercado em d − 30, somado de volta aqui.
    function predict(x, base) {
      let s = base;
      for (const tr of trees) { let i = 0; while (tr[0][i] !== -1) i = nextNode(tr, i, x); s += tr[5][i]; }
      return s;
    }
    // Faixa de 50% (fatores multiplicativos) para o valor de mercado do jogador.
    function band(base) {
      const mv = Math.exp(base) / 1e6;
      const row = M.bands.find((b) => b[0] == null || mv <= b[0]) || M.bands[M.bands.length - 1];
      return [Math.exp(row[1]), Math.exp(row[2])];
    }
    return { meta: M, players, byId, matches, owner, marketValue, readDays, eligible, playerSide, buyerSide, withBuyer, predict, band, dayToDate };
  }

  const api = { create, dayToDate, EPOCH, DAY };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.SaleEngine = api;
})(typeof window !== "undefined" ? window : globalThis);
