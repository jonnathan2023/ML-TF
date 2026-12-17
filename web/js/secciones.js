/* secciones.js — fondo animado, portada, mapa del cruce, demanda diurna, resultados y modelos. */
(function () {
  "use strict";
  const $ = (s) => document.querySelector(s);
  const R = window.RESULTADOS; // CSV del repo (aforos, predicciones, modelos) — web/tools/csv_a_web.py
  let D; // datos_simulacion_web.json (SUMO)
  const NS = "http://www.w3.org/2000/svg";
  const col = () => ({ acc: U.css("--acc"), ink: U.css("--ink"), mu: U.css("--mu"), gris: "#b9b9b3", gris2: "#7d7d77", gris3: "#4b4b47", gris4: "#dcdcd6", ln: U.css("--ln") });

  // ---------------- tooltip compartido
  const tip = document.createElement("div"); tip.className = "tip"; document.body.appendChild(tip);
  const mostrarTip = (html, e) => { tip.innerHTML = html; tip.classList.add("on"); moverTip(e); };
  const moverTip = (e) => {
    const w = tip.offsetWidth, x = e.clientX + 14 + w > innerWidth ? e.clientX - w - 14 : e.clientX + 14;
    tip.style.left = x + "px"; tip.style.top = e.clientY + 14 + "px";
  };
  const ocultarTip = () => tip.classList.remove("on");
  function el(tag, attrs, padre) {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (padre) padre.appendChild(n);
    return n;
  }
  const pct = (v, d = 1) => (v >= 0 ? "−" : "+") + U.fmt(Math.abs(v), d) + "%"; // mejora positiva = menos espera
  const hover = (nodo, html) => {
    nodo.addEventListener("pointerenter", (e) => mostrarTip(typeof html === "function" ? html() : html, e));
    nodo.addEventListener("pointermove", moverTip); nodo.addEventListener("pointerleave", ocultarTip);
  };

  // ---------------- fondo: calles finas con puntos que circulan
  function fondo() {
    const cv = $("#fondo"), g = cv.getContext("2d");
    let W, H, lineas = [], puntos = [];
    const iniciar = () => {
      const dpr = Math.min(devicePixelRatio || 1, 2);
      W = cv.width = innerWidth * dpr; H = cv.height = innerHeight * dpr;
      lineas = []; puntos = [];
      const n = Math.round(innerWidth / 160);
      for (let i = 0; i < n; i++) {
        lineas.push({ h: true, p: (H / n) * (i + 0.5) + (Math.random() - 0.5) * 40 });
        lineas.push({ h: false, p: (W / n) * (i + 0.5) + (Math.random() - 0.5) * 40 });
      }
      for (let i = 0; i < n * 5; i++) {
        const l = lineas[(Math.random() * lineas.length) | 0];
        puntos.push({ l, s: Math.random() * (l.h ? W : H), v: (0.25 + Math.random() * 0.6) * dpr * (Math.random() < 0.5 ? -1 : 1), acc: Math.random() < 0.08 });
      }
    };
    const paso = () => {
      g.clearRect(0, 0, W, H);
      g.strokeStyle = "rgba(0,0,0,.035)"; g.lineWidth = 1;
      for (const l of lineas) { g.beginPath(); if (l.h) { g.moveTo(0, l.p); g.lineTo(W, l.p); } else { g.moveTo(l.p, 0); g.lineTo(l.p, H); } g.stroke(); }
      const ac = U.css("--acc");
      for (const p of puntos) {
        const lim = p.l.h ? W : H;
        p.s += p.v; if (p.s < 0) p.s += lim; if (p.s > lim) p.s -= lim;
        const [x, y] = p.l.h ? [p.s, p.l.p] : [p.l.p, p.s];
        g.fillStyle = p.acc ? ac : "rgba(0,0,0,.16)"; g.globalAlpha = p.acc ? 0.5 : 1;
        g.beginPath(); g.arc(x, y, p.acc ? 2.2 : 1.6, 0, 6.283); g.fill(); g.globalAlpha = 1;
      }
      requestAnimationFrame(paso);
    };
    addEventListener("resize", iniciar); iniciar(); requestAnimationFrame(paso);
  }

  // ---------------- portada: el clip real del día base (con ML), en bucle
  function portada() {
    const v = new Vista($("#mini"), { x0: -150, y0: -150, x1: 150, y1: 150 });
    const e = Object.values(D.escenarios).find((x) => x.tiene_clip_vivo);
    const clip = e && prepararClip(e.clip_vivo.con_ml || e.clip_vivo.fijo);
    const buf = [];
    let t = 0, ult = 0;
    const paso = (ts) => {
      const dt = Math.min(0.05, (ts - ult) / 1000 || 0); ult = ts;
      const g = v.ctx; g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, v.c.width, v.c.height);
      g.drawImage(v.fondo({ bg: "none" }), 0, 0);
      if (clip) {
        t = (t + (dt * 2) / (clip.paso || 1)) % clip.dur;
        const fr = cuadroClip(clip, t);
        v.semaforos({ avi: fr.luz_avi, jp: fr.luz_jp }, { verde: U.css("--acc"), rojo: U.css("--rojo"), ambar: U.css("--ambar") });
        v.vehiculos(vehiculosClip(clip, t, buf), { colas: false });
      }
      requestAnimationFrame(paso);
    };
    new ResizeObserver(() => v.redimensionar()).observe($("#mini"));
    requestAnimationFrame(paso);
  }

  // ---------------- el cruce: mapa con accesos al pasar el mouse
  const ACCESOS = {
    JP_BAJA_EO: { nombre: "Javier Prado auxiliar · bajando", calle: "jp_baja_norte_2", eje: "jp" },
    JP_SUBE_OE: { nombre: "Javier Prado auxiliar · subiendo", calle: "jp_sube_sur", eje: "jp" },
    AVI_IZQ_OE: { nombre: "Av. Aviación · entrada oeste", calle: "avi_izq_in", eje: "avi" },
    AVI_DER_EO: { nombre: "Av. Aviación · entrada este", calle: "avi_der_in", eje: "avi" }
  };
  function cruce() {
    const G = D.geometria, L = G.limites;
    const v = new Vista($("#mapa"), { x0: L.xmin, y0: L.ymin, x1: L.xmax, y1: L.ymax });
    let activo = null;
    const acc = Object.entries(ACCESOS).map(([k, a]) => ({ k, ...a, carriles: (G.calles.find((c) => c.id === a.calle) || { carriles: [] }).carriles }));
    const dSeg = (px, py, a, b) => {
      const dx = b[0] - a[0], dy = b[1] - a[1], l2 = dx * dx + dy * dy || 1;
      const t = Math.max(0, Math.min(1, ((px - a[0]) * dx + (py - a[1]) * dy) / l2));
      return Math.hypot(px - a[0] - t * dx, py - a[1] - t * dy);
    };
    const dibujar = () => {
      const g = v.ctx; g.setTransform(1, 0, 0, 1, 0, 0);
      g.drawImage(v.fondo(), 0, 0);
      v.aplicar(g);
      for (const a of acc) {
        g.strokeStyle = a === activo ? U.css("--acc") : "rgba(0,0,0,.3)";
        g.globalAlpha = a === activo ? 0.9 : 0.25; g.lineWidth = 6.5;
        for (const p of a.carriles) { g.beginPath(); p.forEach((q, i) => (i ? g.lineTo(q[0], q[1]) : g.moveTo(q[0], q[1]))); g.stroke(); }
      }
      g.globalAlpha = 1; g.setTransform(1, 0, 0, 1, 0, 0);
      v.hitos(g);
      g.font = `${10 * v.k}px Jost, sans-serif`; g.fillStyle = U.css("--mu"); g.textAlign = "left";
      const et = [["AV. AVIACIÓN", -310, 12, 0], ["AV. JAVIER PRADO (AUX.)", -76, 250, Math.PI / 2]];
      for (const [t, x, y, r] of et) { const [px, py] = v.px(x, y); g.save(); g.translate(px, py); g.rotate(r); g.fillText(t, 0, 0); g.restore(); }
      for (const id in G.semaforos) {
        const s = G.semaforos[id], [x, y] = v.px(s.x, s.y - 34);
        g.textAlign = "center"; g.fillStyle = U.css("--ink"); g.fillText(id === "J_IZQ" ? "Cruce oeste" : "Cruce este", x, y);
      }
    };
    const info = (a) => {
      const box = $("#info-acceso");
      if (!a) { box.innerHTML = '<p class="vacio">Pasa el mouse (o toca) un acceso del cruce para ver sus datos.</p>'; return; }
      const oficial = a.k === "JP_BAJA_EO" && R.aforo.MOV1_AUXILIAR_JP_EO;
      const filas = oficial ? R.aforo.MOV1_AUXILIAR_JP_EO : R.sim_base[a.k] || [];
      const per = "15 min";
      const tot = (f) => (oficial ? f.total : f.autos + f.buses + f.motos + f.camiones);
      const pico = filas.reduce((m, f) => (!m || tot(f) > tot(m) ? f : m), null);
      if (!pico) { box.innerHTML = ""; return; }
      box.innerHTML = `
        <p class="ey">${a.eje === "jp" ? "Eje Javier Prado" : "Eje Aviación"} · <b>${a.k}</b></p>
        <h3>${a.nombre}</h3>
        <p class="mu" style="font-size:.8em;margin:.4em 0 1em">${oficial ? "Aforo oficial de San Borja, jueves 18/12/2025 (tramos sin aforo imputados con PCHIP)" : "Simulación base en SUMO (jueves, día completo)"} · vehículos cada ${per}</p>
        <div class="grid" style="grid-template-columns:repeat(3,1fr)">
          <div class="card"><b class="n">${U.fmt(pico.autos)}</b><div class="k">autos y camionetas</div></div>
          <div class="card"><b class="n">${U.fmt(pico.buses)}</b><div class="k">buses</div></div>
          <div class="card"><b class="n">${U.fmt(pico.motos)}</b><div class="k">motos</div></div>
        </div>
        <p class="mu" style="font-size:.75em;margin-top:.6em">En los ${per} más cargados (${pico.h}).</p>
        <svg class="graf" id="g-acceso" viewBox="0 0 420 110" style="margin-top:1em"></svg>`;
      columnas($("#g-acceso"), filas.map((f) => ({ x: f.h, y: tot(f) })), `vehículos / ${per}`);
    };
    const evento = (e) => {
      const r = v.c.getBoundingClientRect();
      const [x, y] = v.aMundo((e.clientX - r.left) * v.k, (e.clientY - r.top) * v.k);
      let mejor = null, dm = 16;
      for (const a of acc) for (const p of a.carriles) for (let i = 1; i < p.length; i++) { const d = dSeg(x, y, p[i - 1], p[i]); if (d < dm) { dm = d; mejor = a; } }
      if (mejor && mejor !== activo) { activo = mejor; dibujar(); info(activo); }
      v.c.style.cursor = mejor ? "pointer" : "default";
    };
    v.c.addEventListener("pointermove", evento);
    v.c.addEventListener("pointerdown", evento);
    new ResizeObserver(() => { v.redimensionar(); dibujar(); }).observe(v.c);
    info(null);
  }

  function columnas(svg, datos, etiqueta) {
    const W = 420, H = 110, m = { l: 30, r: 4, t: 8, b: 18 }, c = col();
    const max = Math.max(...datos.map((d) => d.y)) * 1.1 || 1, bw = (W - m.l - m.r) / datos.length;
    el("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: "eje" }, svg);
    el("text", { x: m.l - 4, y: m.t + 8, "text-anchor": "end" }, svg).textContent = U.fmt(max / 1.1);
    let ultX = -99;
    datos.forEach((d, i) => {
      const h = (d.y / max) * (H - m.t - m.b), x = m.l + i * bw;
      const r = el("rect", { x: x + 0.5, y: H - m.b - h, width: Math.max(1, bw - 1.5), height: h, rx: 1, fill: c.ink, opacity: 0.75 }, svg);
      const hit = el("rect", { x, y: m.t, width: bw, height: H - m.t - m.b, fill: "transparent" }, svg);
      hit.addEventListener("pointerenter", (e) => { r.setAttribute("fill", c.acc); r.setAttribute("opacity", 1); mostrarTip(`<b>${d.x}</b><br>${U.fmt(d.y)} ${etiqueta}`, e); });
      hit.addEventListener("pointermove", moverTip);
      hit.addEventListener("pointerleave", () => { r.setAttribute("fill", c.ink); r.setAttribute("opacity", 0.75); ocultarTip(); });
      if (d.x.endsWith(":00") && x - ultX > 34) { ultX = x; el("text", { x, y: H - 4 }, svg).textContent = d.x; }
    });
  }

  // ---------------- demanda diurna (curva_diurna_base_15min)
  // Si resultados.js trae el día continuo (data/aforo_dia_continuo_15min.csv) se dibujan los dos movimientos
  // de Javier Prado E→O: pista auxiliar (la que controla el semáforo) y túnel. Si no, solo la curva del JSON.
  function diurna() {
    const svg = $("#g-diurna"), c = col(), A = R.aforo || {};
    const aux = A.MOV1_AUXILIAR_JP_EO;
    const S = aux && aux[0] && aux[0].fuente
      ? [{ n: "Pista auxiliar (controlada)", d: aux, tinta: c.ink }]
      : [{ n: "Pista auxiliar", d: (D.curva_diurna_base_15min || []).map((x) => ({ h: x.hora, ucp: x.ucp_mov1, total: x.veh_mov1, fuente: x.fuente })), tinta: c.ink }];
    const C = S[0].d;
    if (!C.length) return;
    const W = 1000, H = 240, m = { l: 44, r: 150, t: 22, b: 26 };
    const ys = S.flatMap((s) => s.d.map((d) => d.ucp)), y1 = Math.ceil(Math.max(...ys) / 50) * 50, y0 = 0;
    const X = (i) => m.l + (i / (C.length - 1)) * (W - m.l - m.r), Y = (v) => H - m.b - ((v - y0) / (y1 - y0)) * (H - m.t - m.b);
    for (let v = y0; v <= y1; v += 100) {
      el("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: "rej" }, svg);
      el("text", { x: m.l - 6, y: Y(v) + 4, "text-anchor": "end" }, svg).textContent = U.fmt(v);
    }
    el("text", { x: m.l, y: 10 }, svg).textContent = "UCP cada 15 min · Javier Prado (E→O)";
    C.forEach((d, i) => { if (d.h.endsWith(":00") && +d.h.slice(0, 2) % 2 === 0) el("text", { x: X(i), y: H - 6, "text-anchor": "middle" }, svg).textContent = d.h; });
    // aforo oficial en línea continua; tramos imputados (PCHIP) punteados y con punto hueco
    const puntos = [];
    S.forEach((s) => {
      for (let i = 1; i < s.d.length; i++) {
        const imp = s.d[i].fuente !== "aforo_oficial" || s.d[i - 1].fuente !== "aforo_oficial";
        el("line", { x1: X(i - 1), y1: Y(s.d[i - 1].ucp), x2: X(i), y2: Y(s.d[i].ucp), stroke: s.tinta, opacity: imp ? 0.45 : 1, "stroke-width": 2, "stroke-dasharray": imp ? "4 3" : "", "stroke-linecap": "round" }, svg);
      }
      puntos.push(s.d.map((d) => {
        const of = d.fuente === "aforo_oficial";
        return el("circle", { cx: X(s.d.indexOf(d)), cy: Y(d.ucp), r: of ? 3 : 2.5, fill: of ? s.tinta : "#fff", stroke: of ? "#fff" : s.tinta, "stroke-width": of ? 1 : 1.5 }, svg);
      }));
      const u = s.d[s.d.length - 1];
      el("text", { x: W - m.r + 8, y: Y(u.ucp) + 4, style: `fill:${s.tinta}` }, svg).textContent = s.n;
    });
    const cruz = el("line", { y1: m.t, y2: H - m.b, stroke: c.ink, "stroke-width": 1, opacity: 0 }, svg);
    C.forEach((d, i) => {
      const of = d.fuente === "aforo_oficial";
      const hit = el("rect", { x: X(i) - (W - m.l - m.r) / C.length / 2, y: m.t, width: (W - m.l - m.r) / C.length, height: H - m.t - m.b, fill: "transparent" }, svg);
      hit.addEventListener("pointerenter", (e) => {
        cruz.setAttribute("x1", X(i)); cruz.setAttribute("x2", X(i)); cruz.setAttribute("opacity", 0.25);
        puntos.forEach((ps) => ps[i] && ps[i].setAttribute("r", 5));
        mostrarTip(`<b>${d.h}</b> · ${of ? "aforo oficial" : "imputado (PCHIP)"}<br>` + S.map((s) => `${s.n}: ${U.fmt(s.d[i].ucp, 1)} UCP · ${U.fmt(s.d[i].total)} veh.`).join("<br>"), e);
      });
      hit.addEventListener("pointermove", moverTip);
      hit.addEventListener("pointerleave", () => { cruz.setAttribute("opacity", 0); puntos.forEach((ps) => ps[i] && ps[i].setAttribute("r", ps[i].getAttribute("fill") === "#fff" ? 2.5 : 3)); ocultarTip(); });
    });
  }

  // ---------------- ¿cómo decide?
  function decide() {
    const pasos = document.querySelectorAll(".paso");
    let i = 0;
    pasos[0].classList.add("a");
    setInterval(() => { i = (i + 1) % pasos.length; pasos.forEach((p, k) => p.classList.toggle("a", k === i)); }, 2600);
    // ejemplo real del reparto: primer cambio de verde en el clip con ML
    const e = Object.values(D.escenarios).find((x) => x.tiene_clip_vivo);
    const f = e && e.clip_vivo.con_ml && e.clip_vivo.con_ml.find((fr) => fr.verde_avi_s !== fr.verde_jp_s);
    if (f) $("#ej-reparto").textContent = `Por ejemplo, a las ${f.hora.slice(0, 5)} del ${e.titulo.toLowerCase()}: ${f.verde_avi_s} s para Aviación y ${f.verde_jp_s} s para Javier Prado, en vez de 42 / 42.`;
    $("#ventana-min").textContent = (D.metadata && D.metadata.ventana_control_min) || 15;
    const mp = mejorModelo();
    if (mp) document.querySelectorAll(".m-pred").forEach((n) => (n.textContent = U.corto(mp.Modelo)));
    const tabs = $("#tabs-pred"), nombres = { JP_BAJA_EO: "JP bajando", JP_SUBE_OE: "JP subiendo", AVI_IZQ_OE: "Aviación oeste", AVI_DER_EO: "Aviación este" };
    const pintar = (k) => { tabs.querySelectorAll("button").forEach((b) => b.classList.toggle("a", b.dataset.k === k)); lineas($("#g-pred"), R.prediccion[k]); };
    Object.keys(R.prediccion).forEach((k) => {
      const b = document.createElement("button"); b.className = "bt"; b.dataset.k = k; b.textContent = nombres[k] || k;
      b.onclick = () => pintar(k); tabs.appendChild(b);
    });
    pintar(Object.keys(R.prediccion)[0]);
  }

  // mejor modelo en la prueba estándar (sin la persistencia): es el que guarda pred_ganador en predicciones_test_ml.csv
  const mejorModelo = () => [...(R.modelos || [])].filter((d) => !/Persistencia/.test(d.Modelo)).sort((a, b) => a.MAE_Test - b.MAE_Test)[0];
  const nomPred = () => U.corto((mejorModelo() || { Modelo: "Modelo" }).Modelo);
  function lineas(svg, datos) {
    svg.innerHTML = "";
    const W = 1000, H = 300, m = { l: 40, r: 70, t: 18, b: 26 }, c = col();
    const ys = datos.flatMap((d) => [d.real, d.svr]);
    const y0 = Math.floor(Math.min(...ys) / 20) * 20, y1 = Math.ceil(Math.max(...ys) / 20) * 20;
    const X = (i) => m.l + (i / (datos.length - 1)) * (W - m.l - m.r), Y = (v) => H - m.b - ((v - y0) / (y1 - y0)) * (H - m.t - m.b);
    for (let v = y0; v <= y1; v += (y1 - y0) / 4) {
      el("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: "rej" }, svg);
      el("text", { x: m.l - 6, y: Y(v) + 4, "text-anchor": "end" }, svg).textContent = U.fmt(v);
    }
    el("text", { x: m.l, y: m.t - 6 }, svg).textContent = "carga en UCP de la ventana siguiente";
    datos.forEach((d, i) => { if (d.h.endsWith(":00") && +d.h.slice(0, 2) % 2 === 0) el("text", { x: X(i), y: H - 6, "text-anchor": "middle" }, svg).textContent = d.h; });
    const camino = (k) => datos.map((d, i) => (i ? "L" : "M") + X(i).toFixed(1) + " " + Y(d[k]).toFixed(1)).join(" ");
    const real = el("path", { d: camino("real"), fill: "none", stroke: c.gris2, "stroke-width": 2 }, svg);
    const svr = el("path", { d: camino("svr"), fill: "none", stroke: c.acc, "stroke-width": 2 }, svg);
    for (const p of [real, svr]) { const L = p.getTotalLength(); p.style.strokeDasharray = L; p.style.strokeDashoffset = L; p.getBoundingClientRect(); p.style.transition = "stroke-dashoffset 1.6s cubic-bezier(.2,.7,.2,1)"; p.style.strokeDashoffset = 0; }
    const ult = datos[datos.length - 1], cerca = Math.abs(Y(ult.svr) - Y(ult.real)) < 14;
    el("text", { x: W - m.r + 6, y: Y(ult.real) + 4 + (cerca && ult.real < ult.svr ? 8 : 0) }, svg).textContent = "Real";
    el("text", { x: W - m.r + 6, y: Y(ult.svr) + 4 - (cerca && ult.svr >= ult.real ? 8 : 0), fill: c.acc }, svg).textContent = "Modelo";
    const cruz = el("line", { y1: m.t, y2: H - m.b, stroke: c.ink, "stroke-width": 1, opacity: 0 }, svg);
    const p1 = el("circle", { r: 4, fill: c.gris2, stroke: "#fff", "stroke-width": 2, opacity: 0 }, svg);
    const p2 = el("circle", { r: 4, fill: c.acc, stroke: "#fff", "stroke-width": 2, opacity: 0 }, svg);
    const hit = el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" }, svg);
    hit.addEventListener("pointermove", (e) => {
      const r = svg.getBoundingClientRect(), x = ((e.clientX - r.left) / r.width) * W;
      const i = Math.max(0, Math.min(datos.length - 1, Math.round(((x - m.l) / (W - m.l - m.r)) * (datos.length - 1)))), d = datos[i];
      [cruz, p1, p2].forEach((n) => n.setAttribute("opacity", 1));
      cruz.setAttribute("x1", X(i)); cruz.setAttribute("x2", X(i));
      p1.setAttribute("cx", X(i)); p1.setAttribute("cy", Y(d.real)); p2.setAttribute("cx", X(i)); p2.setAttribute("cy", Y(d.svr));
      mostrarTip(`<b>${d.h}</b><br>Real: ${U.fmt(d.real, 1)} UCP<br>${nomPred()}: ${U.fmt(d.svr, 1)} UCP<br>Error: ${U.fmt(Math.abs(d.svr - d.real), 1)}`, e);
    });
    hit.addEventListener("pointerleave", () => { [cruz, p1, p2].forEach((n) => n.setAttribute("opacity", 0)); ocultarTip(); });
  }

  // ---------------- resultados (KPIs del JSON: día completo 06:30–20:00)
  const SERIES = [["fijo", "Tiempo fijo", "gris"], ["sin_ml", "Adaptativo sin ML", "gris2"], ["con_ml", "Con ML (Random Forest)", "acc"], ["hgb", "Con " + U.MODELO_ALT, "gris3"], ["svr", "Con SVR", "gris4"]]; // con_ml se renombra en iniciar()
  function resultados() {
    const E = D.escenarios, c = col(), A = D.resumen_anual;
    const base = E.Base_Jueves || Object.values(E)[0], alta = E.Demanda_Alta;
    const nMejora = Object.values(E).filter((e) => e.kpis.mejora_ml_vs_sin_ml_pct > 0).length;
    $("#destacados").innerHTML = `
      <div class="card acc rv"><b class="n">${pct(base.kpis.mejora_ml_vs_fijo_pct)}</b><div class="k">espera en un día normal (${base.titulo.replace(/\s*\(.*\)$/, "").toLowerCase()})</div></div>
      ${alta ? `<div class="card rv d1"><b class="n">${pct(alta.kpis.mejora_ml_vs_fijo_pct)}</b><div class="k">espera con demanda alta</div></div>` : ""}
      <div class="card rv d2"><b class="n">${nMejora}/${Object.keys(E).length}</b><div class="k">escenarios en que el ${U.modeloCtrl(D)} espera menos que el adaptativo sin ML</div></div>
      <div class="card rv d3"><b class="n">${U.fmt(A.ahorro_total_ml_vs_fijo.espera_horas)} h</b><div class="k">(horas-vehículo) de espera ahorradas al año en un solo cruce</div></div>`;
    // barras agrupadas por escenario
    const svg = $("#g-res"); svg.innerHTML = "";
    const lista = Object.values(E), fila = 84, bar = 12, W = 680, m = { l: 200, r: 70, t: 24, b: 6 }, H = m.t + lista.length * fila + m.b;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const max = Math.max(...lista.flatMap((e) => SERIES.map(([k]) => (e.kpis[k] ? e.kpis[k].espera_media_s : 0)))) * 1.05;
    const X = (v) => m.l + (v / max) * (W - m.l - m.r);
    for (let v = 0; v <= max; v += 10) { el("line", { x1: X(v), x2: X(v), y1: m.t - 6, y2: H - m.b, class: "rej" }, svg); el("text", { x: X(v), y: m.t - 10, "text-anchor": "middle" }, svg).textContent = v + " s"; }
    lista.forEach((e, i) => {
      const y = m.t + i * fila + 4;
      el("text", { x: 0, y: y + 14, style: "font-size:12px;fill:" + c.ink }, svg).textContent = e.titulo.replace(/^Estrés \d: /, "");
      el("text", { x: 0, y: y + 30 }, svg).textContent = `ML vs fijo: ${pct(e.kpis.mejora_ml_vs_fijo_pct)}`;
      el("text", { x: 0, y: y + 44 }, svg).textContent = `ML vs sin ML: ${pct(e.kpis.mejora_ml_vs_sin_ml_pct, 2)}`;
      SERIES.forEach(([k, n, cc], j) => {
        const K = e.kpis[k]; if (!K) return;
        const yy = y + j * (bar + 2);
        const r = el("rect", { x: m.l, y: yy, height: bar, width: 0, rx: 2, fill: c[cc] }, svg);
        r.style.transition = `width 1.2s cubic-bezier(.2,.7,.2,1) ${i * 0.07}s`; r.dataset.w = Math.max(0, X(K.espera_media_s) - m.l);
        if (k === "con_ml" || k === "fijo") el("text", { x: X(K.espera_media_s) + 5, y: yy + 10, style: k === "con_ml" ? `fill:${c.acc}` : "" }, svg).textContent = U.fmt(K.espera_media_s, 1);
        const hit = el("rect", { x: m.l, y: yy - 1, width: W - m.l, height: bar + 2, fill: "transparent" }, svg);
        hover(hit, `<b>${e.titulo}</b><br>${n}: ${U.fmt(K.espera_media_s, 1)} s de espera media<br>p95: ${U.fmt(K.espera_p95_s)} s · ${U.fmt(K.vehiculos)} vehículos<br>CO₂: ${U.fmt(K.co2_kg)} kg en el día`);
      });
    });
    new IntersectionObserver((en, o) => { if (en[0].isIntersecting) { svg.querySelectorAll("rect[data-w]").forEach((r) => r.setAttribute("width", r.dataset.w)); o.disconnect(); } }, { threshold: 0.2 }).observe(svg);
    $("#leyenda-res").innerHTML = SERIES.map(([, n, cc]) => `<span><i style="background:${c[cc]}"></i>${n}</span>`).join("");
    // tabla por escenario
    $("#t-impacto").innerHTML = `<tr><th>Escenario</th><th>Espera fijo</th><th>Sin ML</th><th>Con ML</th><th>Mejora</th><th>CO₂ evitado</th></tr>` +
      lista.map((e) => { const K = e.kpis; return `<tr><td>${e.titulo.replace(/^Estrés \d: /, "")}</td><td>${U.fmt(K.fijo.espera_media_s, 1)} s</td><td>${U.fmt(K.sin_ml.espera_media_s, 1)} s</td><td>${U.fmt(K.con_ml.espera_media_s, 1)} s</td><td>${pct(K.mejora_ml_vs_fijo_pct)}</td><td>${U.fmt(K.fijo.co2_kg - K.con_ml.co2_kg)} kg</td></tr>`; }).join("");
    const alt = (k) => lista.filter((e) => e.kpis[k] && e.kpis.con_ml.espera_media_s <= e.kpis[k].espera_media_s).length;
    if ($("#svr-vs-lgbm")) $("#svr-vs-lgbm").textContent = `Dentro del semáforo, el ${U.modeloCtrl(D)} deja menos espera que ${U.MODELO_ALT} en ${alt("hgb")} de ${lista.length} escenarios y que el SVR en ${alt("svr")} de ${lista.length}.`;
    // proyección anual
    const T = A.ahorro_total_ml_vs_fijo, P = A.ahorro_adicional_puro_ml;
    // reparto del beneficio anual (data/descomposicion_anual_15min.csv): regla adaptativa sola vs aporte del ML
    const DC = R.descomposicion || [], desc = DC.length >= 3 ? { ml: DC[1], tot: DC[2] } : null;
    $("#anual").innerHTML = `
      <div class="card"><b class="n">${U.fmt(T.espera_horas)} h</b><div class="k">(horas-vehículo) de espera ahorradas al año (ML vs fijo)</div></div>
      <div class="card"><b class="n">${U.fmt(T.co2_ton, 1)} t</b><div class="k">de CO₂ evitadas al año</div></div>
      <div class="card"><b class="n">${U.fmt(T.combustible_L)} L</b><div class="k">de combustible ahorrados al año</div></div>
      <div class="card acc"><b class="n">${U.fmt(P.espera_horas)} h</b><div class="k">de ese ahorro se deben solo a la predicción (ML vs adaptativo sin ML)</div></div>` +
      (desc ? `<div class="card"><b class="n">S/ ${U.fmt(desc.tot["Beneficio económico (S/ / año)"])}</b><div class="k">de beneficio económico al año; el ML aporta el ${U.fmt(desc.ml["Participación (%)"], 1)}% (tiempo, combustible y CO₂)</div></div>` : "");
    // supuesto de la proyección (src/exportar_web_json.py): 365 días repartidos entre los 6 escenarios
    const DIAS = { Base_Jueves: 180, Demanda_Alta: 80, Demanda_Baja: 55, Estres_Tunel: 17, Estres_Buses: 17, Estres_Evento_SanBorja: 16 };
    $("#anual-nota").textContent = "Supuesto: 365 días al año repartidos entre los escenarios — " +
      Object.entries(DIAS).filter(([k]) => E[k]).map(([k, d]) => `${E[k].titulo.replace(/^Estrés \d: /, "").replace(/\s*\(.*\)$/, "")} ${d} d`).join(" · ") +
      ". Se multiplica la espera media (promedio de 3 semillas) por los vehículos de cada día simulado.";
  }

  // ---------------- modelos (CSV del repo)
  function modelos() {
    const c = col(), M = R.modelos, tabs = $("#tabs-mod");
    const pintar = (k) => {
      tabs.querySelectorAll("button").forEach((b) => b.classList.toggle("a", b.dataset.k === k));
      const svg = $("#g-mod"); svg.innerHTML = "";
      const datos = [...M].sort((a, b) => a[k] - b[k]);
      const W = 620, fila = 34, m = { l: 210, r: 50, t: 10, b: 24 }, H = m.t + datos.length * fila + m.b;
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      const max = Math.max(...datos.map((d) => d[k])) * 1.08, X = (v) => m.l + (v / max) * (W - m.l - m.r);
      const mejor = datos.find((d) => !/Persistencia/.test(d.Modelo));
      datos.forEach((d, i) => {
        const y = m.t + i * fila, gana = d === mejor, base = /Persistencia/.test(d.Modelo);
        el("text", { x: m.l - 10, y: y + 15, "text-anchor": "end", style: `font-size:12px;fill:${gana ? c.acc : base ? c.mu : c.ink}` }, svg).textContent = d.Modelo.replace(/\s*\(t\+1 = t\)/, "").replace(/\s*\(LightGBM\)/, "");
        const r = el("rect", { x: m.l, y: y + 4, height: 16, width: 0, rx: 2, fill: gana ? c.acc : base ? "none" : c.gris, stroke: base ? c.gris2 : "none", "stroke-dasharray": base ? "3 2" : "" }, svg);
        requestAnimationFrame(() => { r.style.transition = "width 1s cubic-bezier(.2,.7,.2,1) " + i * 0.06 + "s"; r.setAttribute("width", X(d[k]) - m.l); });
        el("text", { x: X(d[k]) + 6, y: y + 16 }, svg).textContent = U.fmt(d[k], 2);
        hover(el("rect", { x: 0, y, width: W, height: fila, fill: "transparent" }, svg), `<b>${d.Modelo}</b><br>MAE estándar: ${U.fmt(d.MAE_Test, 2)} · R² ${U.fmt(d.R2_Test, 3)}<br>MAE estrés: ${U.fmt(d.MAE_Estres, 2)} · R² ${U.fmt(d.R2_Estres, 3)}<br><span style="opacity:.7">${d.Hiperparametros}</span>`);
      });
      el("text", { x: m.l, y: H - 4 }, svg).textContent = "Error medio absoluto (UCP) — menos es mejor";
    };
    [["MAE_Test", "Prueba estándar"], ["MAE_Estres", "Estrés (todo)"], ["MAE_Tunel", "Túnel"], ["MAE_Buses", "Buses"], ["MAE_Evento", "Evento"]].filter(([k]) => M[0] && k in M[0]).forEach(([k, n]) => {
      const b = document.createElement("button"); b.className = "bt"; b.dataset.k = k; b.textContent = n; b.onclick = () => pintar(k); tabs.appendChild(b);
    });
    pintar("MAE_Test");
    const m0 = [...M].filter((d) => !/Persistencia/.test(d.Modelo)).sort((a, b) => a.MAE_Test - b.MAE_Test)[0];
    const li = document.getElementById("mejor-modelo");
    if (li && m0) li.textContent = `${U.corto(m0.Modelo)} tiene el menor error en la prueba estándar (MAE ${U.fmt(m0.MAE_Test, 2)} UCP, R² ${U.fmt(m0.R2_Test, 3)}).`;
    const ml = $("#crisp-modelos");
    if (ml) ml.textContent = [...M].filter((d) => !/Persistencia/.test(d.Modelo)).map((d) => U.corto(d.Modelo).replace("Árbol de Decisión", "árbol").replace("MLP (Red Neuronal)", "MLP")).join(", ");
  }

  // ---------------- micro-demos interactivas de la sección 01 · El problema
  function demosProblema() {
    const DP = window.DEMOS_PROBLEMA;
    const cv = $("#prob-canvas");
    if (!DP || !cv) return;
    const vista = new Vista(cv, { x0: -185, y0: -145, x1: 185, y1: 145 });
    const clips = {};
    for (const k in DP) clips[k] = prepararClip(DP[k].frames);
    let act = "fluido", t = 0, play = true, visible = false, ult = 0;
    const buf = [];
    const colores = () => ({ verde: U.css("--acc"), rojo: U.css("--rojo"), ambar: U.css("--ambar") });

    const pintar = () => {
      const clip = clips[act], info = DP[act];
      if (!clip) return;
      const g = vista.ctx;
      g.setTransform(1, 0, 0, 1, 0, 0);
      g.drawImage(vista.fondo({ via: U.css("--via"), via2: U.css("--via2"), hitos: true }), 0, 0);
      const fr = cuadroClip(clip, t);
      vista.semaforos({ avi: fr.luz_avi, jp: fr.luz_jp }, colores());
      vista.vehiculos(vehiculosClip(clip, t, buf));

      $("#pd-cola").textContent = U.fmt(fr.cola_veh);
      $("#pd-veh").textContent = U.fmt(fr.veh.length);
      const r = $("#pd-reparto");
      r.querySelector(".avi").style.flexGrow = fr.verde_avi_s;
      r.querySelector(".jp").style.flexGrow = fr.verde_jp_s;
      r.querySelector(".avi").textContent = `Aviación ${fr.verde_avi_s} s`;
      r.querySelector(".jp").textContent = `J. Prado ${fr.verde_jp_s} s`;
      r.querySelector(".avi").classList.toggle("on", fr.luz_avi === "G");
      r.querySelector(".jp").classList.toggle("on", fr.luz_jp === "G");
      $("#pd-luz").textContent = fr.luz_avi === "G" ? "verde para Aviación" : fr.luz_jp === "G" ? "verde para Javier Prado" : "amarillo";
      const et = $("#pd-etapa");
      if (fr.etapa) { et.textContent = fr.etapa; et.classList.add("on"); } else { et.classList.remove("on"); }
    };

    const elegir = (k) => {
      if (!DP[k]) return;
      act = k; t = 0; play = true;
      $("#pd-play").textContent = "❚❚ Pausar";
      $("#pd-titulo").textContent = DP[k].titulo;
      $("#pd-chip").textContent = DP[k].chip;
      $("#pd-resumen").textContent = DP[k].resumen;
      document.querySelectorAll("#prob-tabs button").forEach((b) => b.classList.toggle("a", b.dataset.demo === k));
      pintar();
    };

    document.querySelectorAll("#prob-tabs button").forEach((b) => b.addEventListener("click", () => elegir(b.dataset.demo)));
    $("#pd-play").addEventListener("click", () => { play = !play; $("#pd-play").textContent = play ? "❚❚ Pausar" : "▶ Reproducir"; });
    new ResizeObserver(() => { vista.redimensionar(); pintar(); }).observe(cv);
    new IntersectionObserver((es) => { visible = es[0].isIntersecting; }, { threshold: 0.2 }).observe($("#prob-demo"));

    const paso = (ts) => {
      const dt = Math.min(0.08, (ts - ult) / 1000 || 0); ult = ts;
      const clip = clips[act];
      if (play && visible && clip) {
        t += dt * (DP[act].vel || 2);
        if (t > clip.dur) t = 0;
        pintar();
      }
      requestAnimationFrame(paso);
    };
    elegir("fluido");
    requestAnimationFrame(paso);
  }

  // ---------------- mini-demo calibrada en Preparación (Jueves base con semáforo fijo)
  function demoPreparacion() {
    const cv = $("#prep-canvas");
    const e = D && D.escenarios && D.escenarios.Base_Jueves;
    const clip = cv && e && e.clip_vivo && prepararClip(e.clip_vivo.fijo);
    if (!clip) return;
    const vista = new Vista(cv, { x0: -185, y0: -145, x1: 185, y1: 145 });
    let t = 0, play = true, visible = false, ult = 0;
    const buf = [];
    const pintar = () => {
      const g = vista.ctx;
      g.setTransform(1, 0, 0, 1, 0, 0);
      g.drawImage(vista.fondo({ via: U.css("--via"), via2: U.css("--via2"), hitos: true }), 0, 0);
      const fr = cuadroClip(clip, t);
      vista.semaforos({ avi: fr.luz_avi, jp: fr.luz_jp }, { verde: U.css("--acc"), rojo: U.css("--rojo"), ambar: U.css("--ambar") });
      vista.vehiculos(vehiculosClip(clip, t, buf));
      $("#prep-info").textContent = `${fr.hora.slice(0, 5)} · ${U.fmt(fr.cola_veh)} en cola · Semáforo fijo actual`;
    };
    $("#prep-play").addEventListener("click", () => { play = !play; $("#prep-play").textContent = play ? "❚❚ Pausar" : "▶ Reproducir"; });
    new ResizeObserver(() => { vista.redimensionar(); pintar(); }).observe(cv);
    new IntersectionObserver((es) => { visible = es[0].isIntersecting; }, { threshold: 0.2 }).observe($("#prep-demo"));
    const paso = (ts) => {
      const dt = Math.min(0.08, (ts - ult) / 1000 || 0); ult = ts;
      if (play && visible) { t = (t + (dt * 2) / (clip.paso || 1)) % clip.dur; pintar(); }
      requestAnimationFrame(paso);
    };
    pintar();
    requestAnimationFrame(paso);
  }

  // ---------------- navegación y animaciones de entrada
  function navegacion() {
    const io = new IntersectionObserver((es) => es.forEach((e) => e.isIntersecting && e.target.classList.add("on")), { threshold: 0.12 });
    document.querySelectorAll(".rv").forEach((n) => io.observe(n));
    const links = [...document.querySelectorAll("#nav ul a")];
    const secs = links.map((a) => document.querySelector(a.getAttribute("href")));
    addEventListener("scroll", () => {
      $("#nav").classList.toggle("sc", scrollY > 20);
      const h = document.documentElement.scrollHeight - innerHeight;
      $("#progreso").style.width = (scrollY / h) * 100 + "%";
      let act = 0; secs.forEach((s, i) => { if (s && s.getBoundingClientRect().top < innerHeight * 0.4) act = i; });
      links.forEach((a, i) => a.classList.toggle("on", i === act));
    }, { passive: true });
  }

  window.Secciones = {
    iniciar(datos) {
      D = datos;
      SERIES[2][1] = `Con ML (${U.modeloCtrl(D)})`;
      document.querySelectorAll(".m-ctrl").forEach((n) => (n.textContent = U.modeloCtrl(D)));
      fondo(); portada(); demosProblema(); demoPreparacion(); cruce(); diurna(); decide(); resultados(); modelos(); navegacion();
      const meta = D.metadata || {};
      $("#estado-datos").textContent = meta.nota ? `Datos: ${meta.nota}` : meta.estado ? `Datos: ${meta.estado.replace(/_/g, " ")}.` : "";
    }
  };
})();
