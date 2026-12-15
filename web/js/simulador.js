/* simulador.js — clips en vivo de SUMO: lado a lado (Fijo vs Con ML) o individual, con KPIs del día. */
(function () {
  "use strict";
  const $ = (s) => document.querySelector(s);
  const MODOS = { fijo: "Tiempo fijo", sin_ml: "Adaptativo sin ML", con_ml: "Adaptativo con ML" }; // con_ml se completa con el modelo del JSON
  let D, VISTAS;

  const st = { esc: null, vista: "lado", indiv: "con_ml", zoom: "cruce", t: 0, vel: 1, play: false, clips: {}, visible: false, yaArranco: false };
  const paneles = []; // {vista, modo, raiz}
  const buf = [];
  const col = {};

  // ---------------- construcción de la interfaz
  function botones(cont, items, onclick) {
    cont.innerHTML = "";
    return items.map(([k, txt, desact, titulo]) => {
      const b = document.createElement("button");
      b.className = "bt"; b.textContent = txt; b.dataset.k = k; b.disabled = !!desact;
      if (titulo) b.title = titulo;
      b.onclick = () => onclick(k);
      cont.appendChild(b); return b;
    });
  }
  const marcar = (cont, k) => cont.querySelectorAll("button").forEach((b) => b.classList.toggle("a", b.dataset.k === k));

  function construir() {
    botones($("#esc-botones"), Object.entries(D.escenarios).map(([k, e]) => [k, e.titulo.replace(/^Estrés \d: /, ""), false, e.descripcion + (e.tiene_clip_vivo ? "" : " (sin clip en vivo: solo KPIs)")]), elegirEscenario);
    botones($("#vista-botones"), [["lado", "Lado a lado"], ["indiv", "Individual"]], (k) => { st.vista = k; aplicarVista(); });
    botones($("#indiv-botones"), Object.entries(MODOS).map(([k, n]) => [k, n.replace("Adaptativo ", "").replace(/\s*\(.*\)$/, "")]), (k) => { st.indiv = k; aplicarVista(); });
    botones($("#vel-botones"), [[1, "x1"], [2, "x2"], [4, "x4"], [10, "x10"]], (k) => { st.vel = +k; marcar($("#vel-botones"), String(k)); });
    botones($("#zoom-botones"), [["cruce", "Cruce"], ["completa", "Completa"]], (k) => {
      st.zoom = k; marcar($("#zoom-botones"), k);
      paneles.forEach((p) => { p.vista.caja = VISTAS[k]; p.vista.redimensionar(); }); dibujar();
    });
    marcar($("#vel-botones"), "1"); marcar($("#zoom-botones"), "cruce");
    $("#play").onclick = () => alternar();
    const sl = $("#linea-clip");
    sl.addEventListener("input", () => { st.t = +sl.value; dibujar(); });
    // leyenda de tipos
    $("#leyenda-veh").innerHTML = Object.values(TIPOS_VEH).map((t) => `<span><i style="background:${t.c}"></i>${t.n}</span>`).join("") +
      `<span><i style="background:${COLOR_DETENIDO}"></i>Autos detenidos (cola)</span>`;
    document.addEventListener("keydown", (e) => {
      if (e.code === "Space" && st.visible && !/INPUT|TEXTAREA|BUTTON/.test(document.activeElement.tagName)) { e.preventDefault(); alternar(); }
    });
    ["a", "b"].forEach((id) => {
      const raiz = $("#panel-" + id);
      paneles.push({ raiz, vista: new Vista(raiz.querySelector("canvas"), VISTAS.cruce), modo: id === "a" ? "fijo" : "con_ml" });
    });
  }

  function aplicarVista() {
    marcar($("#vista-botones"), st.vista);
    $("#indiv-grupo").style.display = st.vista === "indiv" ? "" : "none";
    const e = D.escenarios[st.esc];
    // en individual: solo modos con clip
    $("#indiv-botones").querySelectorAll("button").forEach((b) => {
      const hay = e.clip_vivo && e.clip_vivo[b.dataset.k];
      b.disabled = !hay; b.title = hay ? "" : "El JSON no trae clip en vivo para este modo";
    });
    if (st.vista === "indiv" && !(e.clip_vivo && e.clip_vivo[st.indiv])) st.indiv = "con_ml";
    marcar($("#indiv-botones"), st.indiv);
    $(".paneles").classList.toggle("uno", st.vista === "indiv");
    paneles[0].modo = st.vista === "indiv" ? st.indiv : "fijo";
    paneles[1].modo = "con_ml";
    paneles[1].raiz.style.display = st.vista === "indiv" ? "none" : "";
    paneles.forEach((p) => {
      p.raiz.classList.toggle("ml", p.modo === "con_ml");
      p.raiz.querySelector("h3").textContent = MODOS[p.modo];
      p.raiz.querySelector(".chip").textContent = p.modo === "fijo" ? "42 / 42 s" : p.modo === "con_ml" ? "Machine Learning" : "persistencia";
      p.raiz.querySelector(".chip").classList.toggle("acc", p.modo === "con_ml");
      requestAnimationFrame(() => { p.vista.redimensionar(); dibujar(); });
    });
    kpis();
  }

  function elegirEscenario(k) {
    st.esc = k; marcar($("#esc-botones"), k);
    const e = D.escenarios[k];
    st.clips = {};
    if (e.tiene_clip_vivo) for (const m in e.clip_vivo) st.clips[m] = prepararClip(e.clip_vivo[m]);
    const c = st.clips.con_ml || st.clips.fijo;
    $("#sin-clip").classList.toggle("on", !c);
    $("#sin-clip").innerHTML = c ? "" : `<div><b>${e.titulo}</b><br>Este escenario no trae clip en vivo en el JSON.<br>Los indicadores del día (abajo) sí están.</div>`;
    const sl = $("#linea-clip");
    if (c) {
      sl.max = c.dur; sl.disabled = false;
      $("#linea-ini").textContent = c.frames[0].hora.slice(0, 5);
      $("#linea-fin").textContent = c.frames[c.dur].hora.slice(0, 5);
      $("#clip-info").textContent = `Clip real de ${Math.round(c.dur / 60)} min (${c.frames[0].hora.slice(0, 5)}–${c.frames[c.dur].hora.slice(0, 5)}) dentro del día simulado de 13,5 h.`;
    } else { sl.disabled = true; $("#clip-info").textContent = ""; alternar(false); }
    st.t = Math.min(st.t, c ? c.dur : 0);
    aplicarVista();
  }

  function alternar(v) {
    st.play = v === undefined ? !st.play : v;
    if (!Object.keys(st.clips).length) st.play = false;
    $("#play").innerHTML = st.play ? "❚❚" : "▶";
    $("#play").classList.toggle("a", st.play);
  }

  // ---------------- KPIs del día (escenario completo)
  function kpis() {
    const e = D.escenarios[st.esc], K = e.kpis, f = K.fijo, s = K.sin_ml, m = K.con_ml;
    paneles.forEach((p) => {
      const k = K[p.modo];
      p.raiz.querySelector('[data-k="dia"]').textContent = k ? U.fmt(k.espera_media_s, 1) : "–";
    });
    const signo = (v) => (v > 0 ? "−" : "+") + U.fmt(Math.abs(v), 1) + "%";
    $("#kpi-titulo").textContent = e.titulo;
    $("#kpi-desc").textContent = e.descripcion;
    $("#kpi-mejora").textContent = signo(K.mejora_ml_vs_fijo_pct);
    $("#kpi-vs-sinml").textContent = signo(K.mejora_ml_vs_sin_ml_pct);
    $("#kpi-co2").textContent = U.fmt(f.co2_kg - m.co2_kg) + " kg";
    $("#kpi-p95").textContent = `${U.fmt(f.espera_p95_s)} → ${U.fmt(m.espera_p95_s)} s`;
    $("#kpi-esperas").innerHTML = [["Fijo", f], ["Sin ML", s], ["Con ML", m], [U.MODELO_ALT, K.hgb || K.lgbm], ["SVR", K.svr]]
      .filter(([, k]) => k).map(([n, k]) => `<span${n === "Con ML" ? ' class="acc"' : ""}>${n} <b>${U.fmt(k.espera_media_s, 1)} s</b></span>`).join("");
  }

  // ---------------- dibujo
  function dibujarPanel(p) {
    const v = p.vista, g = v.ctx, clip = st.clips[p.modo];
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.drawImage(v.fondo({ via: col.via, via2: col.via2, hitos: true }), 0, 0);
    const q = (sel) => p.raiz.querySelector(sel);
    if (!clip) { ["ahora", "acum", "veh"].forEach((k) => (q(`[data-k="${k}"]`).textContent = "–")); return; }
    const fr = cuadroClip(clip, st.t);
    v.semaforos({ avi: fr.luz_avi, jp: fr.luz_jp }, { verde: col.acc, rojo: col.rojo, ambar: col.ambar });
    const lista = vehiculosClip(clip, st.t, buf);
    v.vehiculos(lista);
    q(".reloj").textContent = fr.hora;
    q('[data-k="ahora"]').textContent = U.fmt(fr.cola_veh);
    q('[data-k="acum"]').textContent = U.fmt(clip.colaAcum[Math.min(clip.dur, Math.floor(st.t))] / 60, 0);
    q('[data-k="veh"]').textContent = U.fmt(fr.veh.length);
    const r = q(".reparto");
    r.querySelector(".avi").style.flexGrow = fr.verde_avi_s; r.querySelector(".jp").style.flexGrow = fr.verde_jp_s;
    r.querySelector(".avi").textContent = `Aviación ${fr.verde_avi_s} s`;
    r.querySelector(".jp").textContent = `J. Prado ${fr.verde_jp_s} s`;
    r.querySelector(".avi").classList.toggle("on", fr.luz_avi === "G");
    r.querySelector(".jp").classList.toggle("on", fr.luz_jp === "G");
    q(".luz-txt").textContent = fr.luz_avi === "G" ? "verde para Aviación" : fr.luz_jp === "G" ? "verde para Javier Prado" : "amarillo / todo rojo";
  }

  function dibujar() {
    paneles.forEach((p) => p.raiz.style.display !== "none" && dibujarPanel(p));
    const sl = $("#linea-clip");
    if (document.activeElement !== sl) sl.value = st.t;
    const a = st.clips.fijo, b = st.clips.con_ml;
    if (a && b) {
      const i = Math.min(a.dur, Math.floor(st.t));
      const dif = a.colaAcum[i] - b.colaAcum[Math.min(b.dur, i)];
      const vm = Math.round(Math.abs(dif) / 60);
      $("#dif-cola").textContent = (vm === 0 ? "" : dif > 0 ? "−" : "+") + U.fmt(vm) + " veh·min";
      $("#dif-cola-k").textContent = vm === 0 ? "misma cola acumulada en lo que va del clip" : dif > 0 ? "menos en cola con ML, en lo que va del clip" : "más en cola con ML, en lo que va del clip";
    } else { $("#dif-cola").textContent = "–"; $("#dif-cola-k").textContent = "cola acumulada en el clip"; }
  }

  // ---------------- bucle
  let ult = 0;
  function bucle(ts) {
    const dt = Math.min(0.1, (ts - ult) / 1000 || 0); ult = ts;
    const c = st.clips.con_ml || st.clips.fijo;
    if (st.play && c) {
      st.t += dt * st.vel;
      if (st.t > c.dur) st.t = 0; // el clip se repite
      dibujar();
    }
    requestAnimationFrame(bucle);
  }

  function iniciar(datos) {
    D = datos;
    MODOS.con_ml = `Con ML (${U.modeloCtrl(D)})`;
    const L = D.geometria.limites;
    VISTAS = { cruce: { x0: -190, y0: -150, x1: 190, y1: 150 }, completa: { x0: L.xmin, y0: L.ymin, x1: L.xmax, y1: L.ymax } };
    ["acc", "rojo", "ambar", "via", "via2"].forEach((k) => (col[k] = U.css("--" + k)));
    construir();
    new ResizeObserver(() => { paneles.forEach((p) => p.vista.redimensionar()); dibujar(); }).observe($(".paneles"));
    new IntersectionObserver((e) => {
      st.visible = e[0].isIntersecting;
      if (st.visible && !st.yaArranco) { st.yaArranco = true; alternar(true); }
      if (!st.visible) alternar(false);
    }, { threshold: 0.35 }).observe($(".paneles"));
    elegirEscenario(Object.keys(D.escenarios)[0]);
    requestAnimationFrame(bucle);
  }
  window.Simulador = { iniciar };
})();
