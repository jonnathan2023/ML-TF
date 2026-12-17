/* nucleo.js — carga de datos_simulacion (SUMO), preparación de los clips y dibujo del cruce.
   Sin dependencias: funciona abriendo index.html directamente (file://) o en GitHub Pages. */
(function () {
  "use strict";

  // ---------- utilidades
  const U = (window.U = {
    hhmm(min) { min = Math.round(min); return String(Math.floor(min / 60)).padStart(2, "0") + ":" + String(min % 60).padStart(2, "0"); },
    aSeg(h) { const p = h.split(":").map(Number); return p[0] * 3600 + p[1] * 60 + (p[2] || 0); },
    hms(s) { s = Math.round(s); return [Math.floor(s / 3600), Math.floor(s / 60) % 60, s % 60].map((n) => String(n).padStart(2, "0")).join(":"); },
    fmt(n, d = 0) { return Number(n).toLocaleString("es-PE", { minimumFractionDigits: d, maximumFractionDigits: d }); },
    css(v) { return getComputedStyle(document.documentElement).getPropertyValue(v).trim(); },
    // Nombres de modelos. El controlador "con_ml" del JSON usa metadata.modelo_ganador (Random Forest, ganador en SUMO);
    // las series "lgbm"/"hgb" son HistGradientBoostingRegressor de scikit-learn (no la librería LightGBM) y "svr" el SVR (RBF).
    corto(n) { return String(n || "").replace(/\s*\(.*\)\s*$/, ""); },
    modeloCtrl(D) { return U.corto((D && D.metadata && D.metadata.modelo_ganador) || "Random Forest"); },
    MODELO_ALT: "HistGradientBoosting"
  });

  // ---------- carga: primero data/datos_simulacion.js (doble clic); si no está, el .json (servidor / GitHub Pages)
  window.cargarDatos = async function () {
    if (window.DATOS_SIM) return window.DATOS_SIM;
    for (const ruta of ["datos_simulacion_web.json", "../datos_simulacion_web.json", "data/datos_simulacion_web.json", "../data/datos_simulacion_web.json"]) {
      try { const r = await fetch(ruta); if (r.ok) return (window.DATOS_SIM = await r.json()); } catch (e) { /* file:// bloquea fetch */ }
    }
    throw new Error("Faltan los datos: corre  python web/tools/json_a_js.py");
  };

  // ---------- clips: emparejar vehículos entre cuadros para animar suave entre segundos
  // Cada vehículo trae su id (5.º campo, web/tools/exportar_web_rf.py): se empareja por id entre segundos.
  // Con un JSON viejo sin id, se empareja con el más cercano del mismo tipo (≤ 22 m y sin ir hacia atrás),
  // lo que a veces cruza vehículos vecinos.
  function emparejar(a, b) {
    if (a.length && a[0].length > 4) {
      const pos = new Map(b.map((v, j) => [v[4], j]));
      const sig = new Int16Array(a.length).fill(-1), usado = new Uint8Array(b.length);
      a.forEach((v, i) => { const j = pos.get(v[4]); if (j !== undefined) { sig[i] = j; usado[j] = 1; } });
      return { sig, usado };
    }
    const cand = [];
    for (let i = 0; i < a.length; i++) {
      const [x, y, ang, t] = a[i], r = ((90 - ang) * Math.PI) / 180, ux = Math.cos(r), uy = Math.sin(r);
      for (let j = 0; j < b.length; j++) {
        if (b[j][3] !== t) continue;
        const dx = b[j][0] - x, dy = b[j][1] - y, d2 = dx * dx + dy * dy;
        if (d2 > 484) continue;
        if (dx * ux + dy * uy < -1.5) continue; // no retrocede
        cand.push([d2, i, j]);
      }
    }
    cand.sort((p, q) => p[0] - q[0]);
    const sig = new Int16Array(a.length).fill(-1), usado = new Uint8Array(b.length);
    for (const [, i, j] of cand) if (sig[i] < 0 && !usado[j]) { sig[i] = j; usado[j] = 1; }
    return { sig, usado };
  }

  window.prepararClip = function (frames) {
    if (!frames || !frames.length) return null;
    const paso = frames.length > 1 ? Math.max(1, U.aSeg(frames[1].hora) - U.aSeg(frames[0].hora)) : 1;
    const pares = [];
    for (let k = 0; k < frames.length - 1; k++) pares.push(emparejar(frames[k].veh, frames[k + 1].veh));
    let acum = 0;
    const colaAcum = frames.map((f) => (acum += (f.cola_veh || 0) * paso)); // vehículo·s en cola desde el inicio del clip
    return { frames, pares, colaAcum, dur: frames.length - 1, paso, t0: U.aSeg(frames[0].hora) };
  };

  const rad = (g) => ((90 - g) * Math.PI) / 180; // ángulo SUMO (0 = norte, horario) → matemático
  window.vehiculosClip = function (clip, t, out) {
    out.length = 0;
    const k = Math.max(0, Math.min(clip.dur, Math.floor(t))), r = t - k, A = clip.frames[k].veh;
    const par = k < clip.dur ? clip.pares[k] : null;
    for (let i = 0; i < A.length; i++) {
      const v = A[i], j = par ? par.sig[i] : -1;
      if (j >= 0) {
        const w = clip.frames[k + 1].veh[j];
        const d = Math.hypot(w[0] - v[0], w[1] - v[1]);
        const a0 = rad(v[2]), a1 = rad(w[2]), da = Math.atan2(Math.sin(a1 - a0), Math.cos(a1 - a0));
        out.push({ x: v[0] + (w[0] - v[0]) * r, y: v[1] + (w[1] - v[1]) * r, a: a0 + da * r, tipo: v[3], quieto: d < 0.4, alfa: 1 });
      } else out.push({ x: v[0], y: v[1], a: rad(v[2]), tipo: v[3], quieto: false, alfa: par ? 1 - r : 1 });
    }
    if (par) { // los que aparecen en el cuadro siguiente
      const B = clip.frames[k + 1].veh;
      for (let j = 0; j < B.length; j++) if (!par.usado[j]) out.push({ x: B[j][0], y: B[j][1], a: rad(B[j][2]), tipo: B[j][3], quieto: false, alfa: r });
    }
    return out;
  };
  window.cuadroClip = (clip, t) => clip.frames[Math.max(0, Math.min(clip.dur, Math.floor(t)))];

  // ---------- dibujo
  const TIPOS = (window.TIPOS_VEH = {
    auto:         { L: 4.5, W: 1.9, c: "#b2b2ac", n: "Autos" },
    camioneta:    { L: 5.3, W: 2.0, c: "#8f8f88", n: "Camionetas" },
    moto:         { L: 2.2, W: 0.9, c: "#4a4a46", n: "Motos" },
    corredor:     { L: 12, W: 2.6, c: "#b4483d", n: "Corredor Rojo" },
    bus_aviacion: { L: 10.5, W: 2.5, c: "#355f8c", n: "Buses de Aviación" },
    camion:       { L: 7.5, W: 2.4, c: "#5d5d57", n: "Camiones" }
  });
  const COLOR_DETENIDO = (window.COLOR_DETENIDO = "#3b3b38");

  // carriles que llegan a la línea de parada de cada eje (ids de la red SUMO)
  const EJES = (window.EJES = {
    avi: ["avi_izq_in", "avi_der_in", "puente_a_izq", "puente_a_der"],
    jp: ["jp_baja_norte_2", "jp_sube_sur", "rampa_bnp"]
  });

  class Vista {
    constructor(canvas, caja) { this.c = canvas; this.ctx = canvas.getContext("2d"); this.caja = caja; this.base = null; this.redimensionar(); }
    redimensionar() {
      const r = this.c.getBoundingClientRect(), dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.c.width = Math.max(10, Math.round(r.width * dpr)); this.c.height = Math.max(10, Math.round(r.height * dpr));
      this.k = this.c.width / Math.max(1, r.width); // px de canvas por px css
      const { x0, y0, x1, y1 } = this.caja;
      this.s = Math.min(this.c.width / (x1 - x0), this.c.height / (y1 - y0));
      this.ox = (this.c.width - (x1 - x0) * this.s) / 2 - x0 * this.s;
      this.oy = (this.c.height - (y1 - y0) * this.s) / 2 + y1 * this.s;
      this.base = null;
    }
    px(x, y) { return [this.ox + x * this.s, this.oy - y * this.s]; }
    aMundo(px, py) { return [(px - this.ox) / this.s, (this.oy - py) / this.s]; }
    aplicar(g) { g.setTransform(this.s, 0, 0, -this.s, this.ox, this.oy); }

    fondo(opc = {}) {
      if (this.base) return this.base;
      const G = window.DATOS_SIM.geometria, cv = document.createElement("canvas");
      cv.width = this.c.width; cv.height = this.c.height;
      const g = cv.getContext("2d");
      if (opc.bg !== "none") { g.fillStyle = opc.bg || "#ffffff"; g.fillRect(0, 0, cv.width, cv.height); }
      this.aplicar(g);
      const via = opc.via || "#ecece8", borde = opc.via2 || "#d6d6d0";
      g.fillStyle = via;
      for (const id in G.semaforos) { const s = G.semaforos[id]; g.fillRect(s.x - 19, s.y - 19, 38, 40); }
      g.lineCap = "butt"; g.lineJoin = "round";
      const trazo = (p) => { g.beginPath(); g.moveTo(p[0][0], p[0][1]); for (let i = 1; i < p.length; i++) g.lineTo(p[i][0], p[i][1]); g.stroke(); };
      for (const pasada of [0, 1])
        for (const c of G.calles)
          for (const p of c.carriles) { g.strokeStyle = pasada ? via : borde; g.lineWidth = pasada ? 2.65 : 3.5; trazo(p); }
      g.setTransform(1, 0, 0, 1, 0, 0);
      if (opc.hitos) this.hitos(g);
      return (this.base = cv);
    }

    hitos(g) {
      const H = window.DATOS_SIM.geometria.hitos_san_borja || [];
      g.save();
      g.font = `${10.5 * this.k}px Jost, system-ui, sans-serif`;
      g.textBaseline = "middle";
      for (const h of H) {
        const [x, y0] = this.px(h.x, h.y), y = Math.min(Math.max(y0, 9 * this.k), this.c.height - 9 * this.k);
        g.fillStyle = "#151515"; g.beginPath(); g.arc(x, y, 2.6 * this.k, 0, 6.283); g.fill();
        const txt = h.nombre.replace(/\s*\(.*\)/, "");
        // etiqueta hacia afuera del cruce, salvo que no quepa en el lienzo
        const w = g.measureText(txt).width + 9 * this.k;
        let izq = h.x < 0;
        if (izq && x - w < 0) izq = false; else if (!izq && x + w > this.c.width) izq = true;
        g.textAlign = izq ? "right" : "left";
        const dx = (izq ? -7 : 7) * this.k;
        g.lineWidth = 3 * this.k; g.strokeStyle = "rgba(255,255,255,.9)"; g.strokeText(txt, x + dx, y);
        g.fillStyle = "#6f6f6a"; g.fillText(txt, x + dx, y);
      }
      g.restore();
    }

    semaforos(luz, col) {
      const g = this.ctx, G = window.DATOS_SIM.geometria;
      const color = (l) => (l === "G" ? col.verde : l === "Y" ? col.ambar : col.rojo);
      this.aplicar(g);
      for (const eje in EJES) {
        g.strokeStyle = color(luz[eje]);
        for (const c of G.calles) {
          if (!EJES[eje].includes(c.id)) continue;
          for (const p of c.carriles) {
            const [x, y] = p[p.length - 1], [xa, ya] = p[p.length - 2], L = Math.hypot(x - xa, y - ya) || 1;
            const nx = (-(y - ya) / L) * 1.5, ny = ((x - xa) / L) * 1.5;
            g.lineWidth = 1.7; g.beginPath(); g.moveTo(x - nx, y - ny); g.lineTo(x + nx, y + ny); g.stroke();
          }
        }
      }
      // un indicador por semáforo: luz de Aviación | luz de Javier Prado
      g.setTransform(1, 0, 0, 1, 0, 0);
      for (const id in G.semaforos) {
        const s = G.semaforos[id], [x, y] = this.px(s.x + (s.x < 0 ? -30 : 30), s.y + 30), r = 3.4 * this.k;
        g.fillStyle = "rgba(255,255,255,.95)"; g.strokeStyle = "#d6d6d0"; g.lineWidth = this.k;
        g.beginPath(); g.rect(x - 2.5 * r, y - 1.5 * r, 5 * r, 3 * r); g.fill(); g.stroke();
        [["avi", -1.15], ["jp", 1.15]].forEach(([e, d]) => { g.fillStyle = color(luz[e]); g.beginPath(); g.arc(x + d * r, y, r * 0.85, 0, 6.283); g.fill(); });
      }
    }

    vehiculos(lista, opc = {}) {
      const g = this.ctx;
      for (const v of lista) {
        const d = TIPOS[v.tipo] || TIPOS.auto;
        g.globalAlpha = v.alfa ?? 1;
        g.fillStyle = opc.colas !== false && v.quieto && (v.tipo === "auto" || v.tipo === "camioneta") ? COLOR_DETENIDO : d.c;
        if (v.tipo === "moto") {
          g.setTransform(1, 0, 0, 1, 0, 0);
          const [x, y] = this.px(v.x, v.y);
          g.beginPath(); g.arc(x, y, Math.max(1.2 * this.k, 0.9 * this.s), 0, 6.283); g.fill();
          continue;
        }
        const c = Math.cos(v.a), s = Math.sin(v.a);
        // el punto de SUMO es el frente del vehículo
        g.setTransform(this.s * c, -this.s * s, -this.s * s, -this.s * c, this.ox + v.x * this.s, this.oy - v.y * this.s);
        g.fillRect(-d.L, -d.W / 2, d.L, d.W);
      }
      g.globalAlpha = 1;
      g.setTransform(1, 0, 0, 1, 0, 0);
    }
  }
  window.Vista = Vista;
})();
