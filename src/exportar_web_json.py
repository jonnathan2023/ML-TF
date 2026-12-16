"""
Exporta un archivo JSON compacto y 100% real desde SUMO (`data/datos_simulacion_web.json`)
listo para consumirse directamente desde un aplicativo web estático en HTML/JS (sin backend).

Incluye:
  1. `geometria`: trazado exacto de carriles de `jp_aviacion.net.xml`, paraderos, semáforos y hitos de San Borja.
  2. `resumen_anual`: proyección anual realista (365 días) comparando Tiempo Fijo, Sin ML y Con ML.
  3. `escenarios`: KPIs completos (13.5 h) + serie horaria cada 15 min + clip en vivo sincronizado
     (posiciones reales [x, y, angulo, tipo] y estados de semáforo segundo a segundo) para
     comparación lado a lado (Fijo vs. Adaptativo ML).
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sumolib
import traci

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from aforo_oficial import construir_dataframe_dia_continuo
from controlador_adaptativo import (
    ACCESOS_CONTROLADOS,
    _aplicar_programa_semaforo,
    calcular_tiempos_semaforo,
)
from modelos_ml import ALL_FEATURES
from simulador_sumo import (
    VTYPE_UCP,
    _inferir_vtype,
    compilar_red_sumo,
    construir_demanda_desde_aforo,
)


def _extraer_geometria(net_path: Path) -> tuple[dict, float, float]:
    net = sumolib.net.readNet(str(net_path))
    jx1, jy1 = net.getNode("J_IZQ").getCoord()
    jx2, jy2 = net.getNode("J_DER").getCoord()
    cx = (jx1 + jx2) / 2.0
    cy = (jy1 + jy2) / 2.0

    calles = []
    for edge in net.getEdges():
        eid = edge.getID()
        if eid.startswith(":"):
            continue
        carriles = []
        for lane in edge.getLanes():
            pts = [[round(x - cx, 1), round(y - cy, 1)] for x, y in lane.getShape()]
            carriles.append(pts)
        calles.append({
            "id": eid,
            "num_carriles": len(carriles),
            "es_rampa_tunel": ("tunel" in eid or "rampa" in eid),
            "carriles": carriles,
        })

    geom = {
        "limites": {"xmin": -320, "xmax": 320, "ymin": -260, "ymax": 260},
        "calles": calles,
        "semaforos": {
            "J_IZQ": {"x": round(jx1 - cx, 1), "y": round(jy1 - cy, 1), "nombre": "Cruce Oeste (JP Bajando × Aviación)"},
            "J_DER": {"x": round(jx2 - cx, 1), "y": round(jy2 - cy, 1), "nombre": "Cruce Este (JP Subiendo × Aviación)"},
        },
        "hitos_san_borja": [
            {"nombre": "Estación La Cultura (Línea 1)", "x": -185, "y": 42},
            {"nombre": "Gran Teatro Nacional", "x": -155, "y": 135},
            {"nombre": "Biblioteca Nacional (BNP)", "x": -155, "y": -115},
            {"nombre": "C.C. La Rambla", "x": 155, "y": -110},
            {"nombre": "Túnel Javier Prado", "x": 0, "y": 150},
        ],
    }
    return geom, cx, cy


def _luz_eje(estado_tl: str, indice_avi: int = 8) -> tuple[str, str]:
    """
    Traduce la cadena de estado de TraCI en J_IZQ a ('G'|'Y'|'R') para (Av. Aviación, Javier Prado).
    En J_IZQ: idx 1 = jp_baja_norte_2 (Javier Prado), idx 8 = avi_izq_in (Av. Aviación).
    """
    if not estado_tl or len(estado_tl) <= indice_avi:
        return "R", "R"

    def _norm(ch: str) -> str:
        c = ch.upper()
        if c == "G":
            return "G"
        if c == "Y":
            return "Y"
        return "R"

    return _norm(estado_tl[indice_avi]), _norm(estado_tl[1])


def _grabar_clip_worker(args: tuple[str, str, str | None, int, int, int, float, float]) -> tuple[str, str, list[dict], list[dict]]:
    """
    Simula un tramo corto sin emisiones (muy rápido: ~8s) y graba:
      - `frames`: 180 segundos de tráfico en vivo (clip_ini..clip_fin) con posiciones exactas [x, y, ang, tipo].
      - `serie`: métricas reales cada 15 min durante el tramo simulado.
    """
    esc, modo, ruta_mod, semilla, clip_ini, clip_fin, cx, cy = args
    dir_sumo = RAIZ / "sumo"
    df_cont = construir_dataframe_dia_continuo()

    modelo_pipe = None
    if modo == "con_ml" and ruta_mod:
        modelo_pipe = joblib.load(ruta_mod)["pipeline"]

    rou_xml, _ = construir_demanda_desde_aforo(df_cont, periodo="dia_completo", dia_semana=esc)
    tag = f"webclip_{esc.lower()}_{modo}_p{os.getpid()}"
    rou_name = f"demanda_{tag}.rou.xml"
    rou_path = dir_sumo / rou_name
    rou_path.write_text(rou_xml, encoding="utf-8")

    dur_sim = clip_fin + 5
    cfg_path = dir_sumo / f"sim_{tag}.sumocfg"
    cfg_path.write_text(
        f"""<configuration>
    <input>
        <net-file value="jp_aviacion.net.xml"/>
        <route-files value="{rou_name}"/>
        <additional-files value="paraderos.add.xml"/>
    </input>
    <processing>
        <device.emissions.probability value="0.0"/>
    </processing>
    <time>
        <begin value="0"/>
        <end value="{dur_sim}"/>
    </time>
    <random_number>
        <seed value="{semilla}"/>
    </random_number>
</configuration>
""",
        encoding="utf-8",
    )

    accesos_edges = {
        "JP_BAJA_EO": ["jp_baja_norte_2"],
        "JP_SUBE_OE": ["jp_sube_sur"],
        "AVI_IZQ_OE": ["avi_izq_in"],
        "AVI_DER_EO": ["avi_der_in"],
    }
    upstream_edges = ["jp_baja_norte_1", "salida_tunel_teatro"]
    puente_edges = ["puente_a_der", "puente_a_izq"]
    ventana_s = 900
    hora_base_min = 6 * 60 + 30

    tc = traci.constants
    sub_vars = [
        tc.LAST_STEP_VEHICLE_ID_LIST,
        tc.LAST_STEP_OCCUPANCY,
        tc.LAST_STEP_MEAN_SPEED,
        tc.LAST_STEP_VEHICLE_HALTING_NUMBER,
        tc.VAR_WAITING_TIME,
    ]
    cmd = [sumolib.checkBinary("sumo"), "-c", str(cfg_path), "--no-step-log", "true", "--no-warnings", "true"]
    traci.start(cmd, label=tag)
    conn = traci.getConnection(tag)

    for edges in accesos_edges.values():
        for e in edges:
            conn.edge.subscribe(e, sub_vars)
    for e in upstream_edges:
        conn.edge.subscribe(e, [tc.LAST_STEP_VEHICLE_ID_LIST])
    for e in puente_edges:
        conn.edge.subscribe(e, [tc.LAST_STEP_OCCUPANCY])

    def _nuevo():
        return {
            a: {"veh_vistos": {}, "speed_sum": 0.0, "occ_sum": 0.0, "halt_sum": 0.0, "wait_sum": 0.0, "steps": 0}
            for a in accesos_edges
        }

    acum = _nuevo()
    puente_occ_sum = 0.0
    puente_steps = 0
    up_veh_vistos: dict[str, str] = {}
    hist_ucp: dict[str, list[float]] = {a: [] for a in ACCESOS_CONTROLADOS}
    pendiente_tiempos = None
    fase_prev = conn.trafficlight.getPhase("J_IZQ")
    g_avi_act, g_jp_act = 42, 42
    frames = []
    serie = []

    try:
        for step in range(1, dur_sim + 1):
            conn.simulationStep()
            subs = conn.edge.getAllSubscriptionResults()

            if pendiente_tiempos is not None:
                fase_act = conn.trafficlight.getPhase("J_IZQ")
                if fase_prev == 3 and fase_act == 0:
                    for tl_id in ("J_IZQ", "J_DER"):
                        _, g_avi_act, g_jp_act = pendiente_tiempos[tl_id]
                        _aplicar_programa_semaforo(conn, tl_id, g_avi=g_avi_act, g_jp=g_jp_act)
                    pendiente_tiempos = None
                fase_prev = fase_act
            elif modo == "con_ml":
                fase_prev = conn.trafficlight.getPhase("J_IZQ")

            cola_step = 0
            for acc, edges in accesos_edges.items():
                st = acum[acc]
                for e in edges:
                    d = subs[e]
                    for vid in d[tc.LAST_STEP_VEHICLE_ID_LIST]:
                        if vid not in st["veh_vistos"]:
                            st["veh_vistos"][vid] = _inferir_vtype(vid)
                    st["occ_sum"] += d[tc.LAST_STEP_OCCUPANCY] * 100.0
                    st["speed_sum"] += d[tc.LAST_STEP_MEAN_SPEED]
                    h = d[tc.LAST_STEP_VEHICLE_HALTING_NUMBER]
                    st["halt_sum"] += h
                    cola_step += h
                    st["wait_sum"] += d[tc.VAR_WAITING_TIME]
                st["steps"] += 1

            puente_occ_sum += sum(subs[e][tc.LAST_STEP_OCCUPANCY] * 100.0 for e in puente_edges) / 2.0
            puente_steps += 1
            for e in upstream_edges:
                for vid in subs[e][tc.LAST_STEP_VEHICLE_ID_LIST]:
                    if vid not in up_veh_vistos:
                        up_veh_vistos[vid] = _inferir_vtype(vid)

            # Grabar frame en vivo (ventana de 3 minutos en hora punta)
            if clip_ini <= step <= clip_fin:
                luz_avi, luz_jp = _luz_eje(conn.trafficlight.getRedYellowGreenState("J_IZQ"))
                veh_list = []
                for vid in conn.vehicle.getIDList():
                    x_raw, y_raw = conn.vehicle.getPosition(vid)
                    x, y = x_raw - cx, y_raw - cy
                    if -315.0 <= x <= 315.0 and -255.0 <= y <= 255.0:
                        ang = conn.vehicle.getAngle(vid)
                        veh_list.append([round(x, 1), round(y, 1), int(round(ang)), _inferir_vtype(vid)])
                m_act = hora_base_min + step // 60
                s_act = step % 60
                frames.append({
                    "t": step - clip_ini,
                    "hora": f"{m_act // 60:02d}:{m_act % 60:02d}:{s_act:02d}",
                    "luz_avi": luz_avi,
                    "luz_jp": luz_jp,
                    "verde_avi_s": g_avi_act,
                    "verde_jp_s": g_jp_act,
                    "cola_veh": int(cola_step),
                    "veh": veh_list,
                })

            if step % ventana_s == 0:
                inicio_s = step - ventana_s
                minuto_dia = hora_base_min + inicio_s // 60
                up_ucp = sum(VTYPE_UCP.get(vt, 1.0) for vt in up_veh_vistos.values())
                p_occ = puente_occ_sum / max(puente_steps, 1)
                filas_feat = []
                ucp_tot_bloque = 0.0
                for acc in ACCESOS_CONTROLADOS:
                    st = acum[acc]
                    conteos = {vt: 0 for vt in VTYPE_UCP}
                    for vt in st["veh_vistos"].values():
                        if vt in conteos:
                            conteos[vt] += 1
                    n_tot = sum(conteos.values())
                    n_buses = conteos["corredor"] + conteos["bus_aviacion"]
                    c_ucp = sum(conteos[vt] * VTYPE_UCP[vt] for vt in conteos)
                    ucp_tot_bloque += c_ucp
                    hist = hist_ucp[acc]
                    lag1 = hist[-1] if len(hist) >= 1 else c_ucp
                    lag2 = hist[-2] if len(hist) >= 2 else lag1
                    hist.append(c_ucp)
                    ns = max(st["steps"], 1)
                    filas_feat.append({
                        "carga_ucp": c_ucp,
                        "carga_ucp_lag1": lag1,
                        "carga_ucp_lag2": lag2,
                        "delta_ucp": c_ucp - lag1,
                        "ucp_media_45m": (c_ucp + lag1 + lag2) / 3.0,
                        "vel_media_kmh": (st["speed_sum"] / ns) * 3.6,
                        "ocupacion_pct": st["occ_sum"] / ns,
                        "cola_detenidos_med": st["halt_sum"] / ns,
                        "espera_acum_med_s": st["wait_sum"] / ns,
                        "n_total": n_tot,
                        "n_buses": n_buses,
                        "n_moto": conteos["moto"],
                        "prop_pesados": (n_buses + conteos["camion"]) / max(n_tot, 1),
                        "puente_ocupacion_pct": p_occ,
                        "upstream_jp_ucp": up_ucp,
                        "hora_sin": float(np.sin(2.0 * np.pi * minuto_dia / 1440.0)),
                        "hora_cos": float(np.cos(2.0 * np.pi * minuto_dia / 1440.0)),
                        "acceso": acc,
                    })

                if modo == "con_ml" and modelo_pipe is not None:
                    df_x = pd.DataFrame(filas_feat)[ALL_FEATURES]
                    preds = modelo_pipe.predict(df_x)
                    pred_map = {a: max(1.0, float(p)) for a, p in zip(ACCESOS_CONTROLADOS, preds)}
                    pendiente_tiempos = calcular_tiempos_semaforo(pred_map, k_cola=0.0, ventana_s=ventana_s)

                serie.append({
                    "hora": f"{minuto_dia // 60:02d}:{minuto_dia % 60:02d}",
                    "ucp_total": round(ucp_tot_bloque, 1),
                    "verde_avi_s": g_avi_act,
                    "verde_jp_s": g_jp_act,
                })
                acum = _nuevo()
                puente_occ_sum = 0.0
                puente_steps = 0
                up_veh_vistos = {}
    finally:
        conn.close()
        for p in (rou_path, cfg_path):
            if p.exists():
                p.unlink()

    return esc, modo, frames, serie


def main() -> None:
    t0 = time.perf_counter()
    dir_sumo = RAIZ / "sumo"
    net_path = dir_sumo / "jp_aviacion.net.xml"
    if not net_path.exists():
        compilar_red_sumo(dir_sumo)

    scratch = Path(r"C:\Users\TemSac2\.gemini\antigravity-acp\brain\0d62f834-86d7-4356-b87e-22c418da2f5e\scratch")
    df_kpi = pd.concat(
        [pd.read_csv(scratch / "res_15m_normales.csv"), pd.read_csv(scratch / "res_15m_estres.csv")],
        ignore_index=True,
    )
    ruta_svr = str(scratch / "svr_15m_dia.joblib")
    df_cont = construir_dataframe_dia_continuo()

    geom, cx, cy = _extraer_geometria(net_path)

    # Grabar clips reales de 3 minutos (180 frames a 1 FPS) en hora punta para 4 escenarios clave (~15-20s total)
    clips_cfg = [
        ("Base_Jueves", 3600, 3780),        # 07:30 - 07:33 (punta mañana normal)
        ("Demanda_Baja", 3600, 3780),       # 07:30 - 07:33 (día fluido)
        ("Demanda_Alta", 3600, 3780),       # 07:30 - 07:33 (punta mañana saturada)
        ("Estres_Tunel", 4500, 4680),       # 07:45 - 07:48 (pleno desvío del túnel)
    ]
    tareas = []
    for esc, c_ini, c_fin in clips_cfg:
        tareas.append((esc, "fijo", None, 301, c_ini, c_fin, cx, cy))
        tareas.append((esc, "con_ml", ruta_svr, 301, c_ini, c_fin, cx, cy))

    clips_out: dict[str, dict[str, list[dict]]] = {}
    print(f"Grabando {len(tareas)} clips reales en vivo (3 min c/u) en paralelo...", flush=True)
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_grabar_clip_worker, t) for t in tareas]
        for f in as_completed(futs):
            esc, modo, frames, _ = f.result()
            clips_out.setdefault(esc, {})[modo] = frames
            print(f"  Clip listo: {esc:16s} | {modo:6s} | {len(frames)} frames", flush=True)

    # Serie 15-min base (curva continua oficial + PCHIP para el gráfico del día completo 06:30-20:00)
    m1 = df_cont[df_cont["movimiento"] == "MOV1_AUXILIAR_JP_EO"].sort_values("minuto_dia")
    serie_base = [
        {
            "hora": str(r["hora_inicio"]),
            "fuente": str(r["fuente_dato"]),
            "ucp_mov1": round(float(r["ucp_15min"]), 1),
            "veh_mov1": int(r["total_15min"]),
        }
        for _, r in m1.iterrows()
    ]

    # Armar diccionario completo de los 6 escenarios
    desc_esc = {
        "Base_Jueves": ("Jueves Base (Normal)", "Día laborable típico calibrado al Anexo 2 (06:30–20:00)."),
        "Demanda_Baja": ("Demanda Baja (Fluido)", "Fin de semana o feriado con menor flujo vehicular."),
        "Demanda_Alta": ("Demanda Alta (Congestionado)", "Viernes / quincena con alta presión en ambos ejes."),
        "Estres_Tunel": ("Estrés 1: Desvío del Túnel", "Incidente de 4 h (07:30–11:30) que desvía autos a JP auxiliar."),
        "Estres_Buses": ("Estrés 2: Sobrecarga de Buses", "Contingencia de 6 h (14:00–20:00) en Estación La Cultura y Corredor Rojo."),
        "Estres_Evento_SanBorja": ("Estrés 3: Evento San Borja", "Evento masivo de 5 h (15:00–20:00) en Teatro Nacional / La Rambla."),
    }

    escenarios_json = {}
    for esc, (titulo, descripcion) in desc_esc.items():
        sub = df_kpi[df_kpi["escenario"] == esc].set_index("etiqueta")
        kpis = {}
        for key_json, key_csv in [("fijo", "Fijo"), ("sin_ml", "Sin_ML_15m"), ("con_ml", "SVR_15m"), ("lgbm", "LGBM_15m")]:
            row = sub.loc[key_csv]
            kpis[key_json] = {
                "vehiculos": int(row["vehiculos"]),
                "espera_media_s": round(float(row["espera_media_s"]), 2),
                "espera_p95_s": round(float(row["espera_p95_s"]), 2),
                "demora_media_s": round(float(row["demora_media_s"]), 2),
                "co2_kg": round(float(row["co2_kg"]), 1),
                "combustible_L": round(float(row["combustible_L"]), 1),
            }
        esp_f = kpis["fijo"]["espera_media_s"]
        esp_r = kpis["sin_ml"]["espera_media_s"]
        esp_m = kpis["con_ml"]["espera_media_s"]
        kpis["mejora_ml_vs_fijo_pct"] = round((1.0 - esp_m / esp_f) * 100.0, 2)
        kpis["mejora_sin_ml_vs_fijo_pct"] = round((1.0 - esp_r / esp_f) * 100.0, 2)
        kpis["mejora_ml_vs_sin_ml_pct"] = round((1.0 - esp_m / esp_r) * 100.0, 2)

        escenarios_json[esc] = {
            "titulo": titulo,
            "descripcion": descripcion,
            "tipo": "normal" if esc in ("Base_Jueves", "Demanda_Baja", "Demanda_Alta") else "atipico",
            "kpis": kpis,
            "tiene_clip_vivo": esc in clips_out,
            "clip_vivo": clips_out.get(esc, {}),
        }

    # Proyección anual realista (315 días normales + 50 atípicos)
    pesos = {
        "Base_Jueves": 180, "Demanda_Alta": 80, "Demanda_Baja": 55,
        "Estres_Tunel": 17, "Estres_Buses": 17, "Estres_Evento_SanBorja": 16,
    }
    def _anual(key: str) -> dict:
        w_h = sum(escenarios_json[e]["kpis"][key]["vehiculos"] * escenarios_json[e]["kpis"][key]["espera_media_s"] * d for e, d in pesos.items()) / 3600.0
        d_h = sum(escenarios_json[e]["kpis"][key]["vehiculos"] * escenarios_json[e]["kpis"][key]["demora_media_s"] * d for e, d in pesos.items()) / 3600.0
        co2 = sum(escenarios_json[e]["kpis"][key]["co2_kg"] * d for e, d in pesos.items()) / 1000.0
        comb = sum(escenarios_json[e]["kpis"][key]["combustible_L"] * d for e, d in pesos.items())
        return {"espera_horas": round(w_h, 0), "demora_horas": round(d_h, 0), "co2_ton": round(co2, 1), "combustible_L": round(comb, 0)}

    an_f, an_r, an_m = _anual("fijo"), _anual("sin_ml"), _anual("con_ml")
    payload = {
        "metadata": {
            "proyecto": "Semáforo Predictivo–Adaptativo ML — Javier Prado × Aviación (San Borja)",
            "estado": "prototipo_real_1_semilla_301",
            "nota": "Datos reales de SUMO (día continuo 13.5h, ventana 15 min, fórmula limpia). Se actualizará con promedios multi-semilla al cierre.",
            "ventana_control_min": 15,
            "modelo_ganador": "SVR (RBF)",
            "fps_clip": 1,
        },
        "geometria": geom,
        "curva_diurna_base_15min": serie_base,
        "resumen_anual": {
            "fijo": an_f,
            "sin_ml": an_r,
            "con_ml": an_m,
            "ahorro_total_ml_vs_fijo": {
                "espera_horas": round(an_f["espera_horas"] - an_m["espera_horas"], 0),
                "co2_ton": round(an_f["co2_ton"] - an_m["co2_ton"], 1),
                "combustible_L": round(an_f["combustible_L"] - an_m["combustible_L"], 0),
            },
            "ahorro_adicional_puro_ml": {
                "espera_horas": round(an_r["espera_horas"] - an_m["espera_horas"], 0),
                "co2_ton": round(an_r["co2_ton"] - an_m["co2_ton"], 1),
                "combustible_L": round(an_r["combustible_L"] - an_m["combustible_L"], 0),
            },
        },
        "escenarios": escenarios_json,
    }

    out_path = RAIZ / "data" / "datos_simulacion_web.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tam_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"\nExportado: {out_path} ({tam_mb:.2f} MB) en {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
