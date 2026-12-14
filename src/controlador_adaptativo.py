"""
Controlador Semafórico Predictivo-Adaptativo integrado en SUMO vía TraCI.

Cada 15 minutos (900 s):
1. Recolecta las mediciones reales de los sensores (aristas de entrada, colas, velocidad,
   composición vehicular, puente central y tramo previo antes del cruce).
2. Invoca el modelo de Machine Learning seleccionado (HistGradientBoosting, Random Forest o SVR)
   para predecir la carga vehicular en UCP de los próximos 15 minutos en los 4 accesos principales,
   o bien opera en modo reactivo sin ML (asumiendo la carga UCP del bloque actual).
3. Aplica la regla de asignación dinámica (ciclo adaptativo 52-94 s + reparto proporcional con
   mínimo de seguridad g_min = 18 s) para actualizar las duraciones de luz verde de ambos
   semáforos (J_IZQ y J_DER) manteniendo el mismo ciclo coordinado.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time
import xml.etree.ElementTree as ET
import joblib
import numpy as np
import pandas as pd
import sumolib
import traci

from aforo_oficial import construir_dataframe_aforo, construir_dataframe_dia_continuo
from modelos_ml import ACCESOS_CONTROLADOS, ALL_FEATURES
from simulador_sumo import (
    VTYPE_UCP,
    _inferir_vtype,
    compilar_red_sumo,
    construir_demanda_desde_aforo,
)


def calcular_tiempos_semaforo(
    pred_ucp: dict[str, float],
    colas_act: dict[str, float] | None = None,
    g_min: int = 18,
    amarillo: int = 3,
    k_cola: float = 0.0,
    ventana_s: int = 900,
) -> dict[str, tuple[int, int, int]]:
    """
    Calcula las duraciones coordinadas (ciclo_s, verde_avi_s, verde_jp_s) para J_IZQ y J_DER
    exclusivamente a partir de la carga UCP esperada en el siguiente bloque temporal.

    Regla fundamentada en 3 pasos claros (Webster proporcional sincronizado):
      1) Carga crítica por eje (solo a partir de la carga UCP esperada, sin depender de colas pasadas):
            D_eje_JP  = max(L_hat(JP_BAJA_EO), L_hat(JP_SUBE_OE))
            D_eje_AVI = max(L_hat(AVI_IZQ_OE), L_hat(AVI_DER_EO))
         (Si k_cola > 0 se puede activar opcionalmente una corrección por cola residual.)
      2) Ciclo adaptativo sincronizado C en [52 s, 94 s] (mismo ciclo y fases en J_IZQ y J_DER):
         La carga total esperada se normaliza a tasa equivalente por 5 min para que los
         umbrales operen igual en ventanas de 5, 15 o 30 min:
         - Tráfico ligero / moderado (<= 580 UCP/5m): ciclo ágil (52–72 s) para recortar esperas.
         - Tráfico congestionado (> 580 UCP/5m): ciclo amplio (72–94 s) para maximizar capacidad.
      3) Reparto proporcional con mínimo de seguridad g_min = 18 s:
         El verde útil G_total = C - 6 s se reparte proporcionalmente entre Javier Prado
         y Av. Aviación, acotado a [g_min, G_total - g_min] para proteger el cruce peatonal.
    """
    colas = colas_act or {acc: 0.0 for acc in ACCESOS_CONTROLADOS}
    escala_5m = 300.0 / float(ventana_s)

    d_jp_baja = max(1.0, float(pred_ucp["JP_BAJA_EO"])) * escala_5m + k_cola * float(colas.get("JP_BAJA_EO", 0.0))
    d_jp_sube = max(1.0, float(pred_ucp["JP_SUBE_OE"])) * escala_5m + k_cola * float(colas.get("JP_SUBE_OE", 0.0))
    d_avi_izq = max(1.0, float(pred_ucp["AVI_IZQ_OE"])) * escala_5m + k_cola * float(colas.get("AVI_IZQ_OE", 0.0))
    d_avi_der = max(1.0, float(pred_ucp["AVI_DER_EO"])) * escala_5m + k_cola * float(colas.get("AVI_DER_EO", 0.0))

    d_eje_jp = max(d_jp_baja, d_jp_sube)
    d_eje_avi = max(d_avi_izq, d_avi_der)
    l_pred_total_5m = sum(max(1.0, float(pred_ucp[a])) for a in ACCESOS_CONTROLADOS) * escala_5m
    cola_max = max(float(colas.get(a, 0.0)) for a in ACCESOS_CONTROLADOS) if k_cola > 0.0 else 0.0

    # 1. Ciclo adaptativo por régimen de carga esperada (52 s fluido -> 72 s normal -> 94 s saturado)
    if l_pred_total_5m <= 580.0 and (k_cola == 0.0 or cola_max < 20.0):
        frac = float(np.clip((l_pred_total_5m - 260.0) / (580.0 - 260.0), 0.0, 1.0))
        ciclo = int(round((52.0 + 20.0 * frac) / 2.0) * 2)  # [52, 72] s
    else:
        termino_cola = ((cola_max - 20.0) / 20.0) if k_cola > 0.0 else 0.0
        frac_sat = float(np.clip(max((l_pred_total_5m - 580.0) / 160.0, termino_cola), 0.0, 1.0))
        ciclo = int(round((72.0 + 22.0 * frac_sat) / 2.0) * 2)  # [72, 94] s

    g_total = ciclo - 2 * amarillo
    g_max = g_total - g_min

    # 2. Reparto proporcional por demanda crítica esperada respetando [g_min, g_max]
    proporcion_jp = d_eje_jp / (d_eje_jp + d_eje_avi)
    g_jp = int(round(g_total * proporcion_jp))
    g_jp = max(g_min, min(g_max, g_jp))
    g_avi = g_total - g_jp

    return {
        "J_IZQ": (ciclo, g_avi, g_jp),
        "J_DER": (ciclo, g_avi, g_jp),
    }


def _aplicar_programa_semaforo(conn, tl_id: str, g_avi: int, g_jp: int, amarillo: int = 3) -> None:
    """
    Actualiza las duraciones de las 4 fases de un semáforo en SUMO en el cambio de ciclo
    (fase 0), manteniendo a J_IZQ y J_DER 100% sincronizados sin cortar ni reiniciar fases a medias.
    """
    logics = conn.trafficlight.getAllProgramLogics(tl_id)
    base_logic = logics[0]
    fases_orig = base_logic.phases
    nuevas_fases = [
        traci.trafficlight.Phase(g_avi, fases_orig[0].state),
        traci.trafficlight.Phase(amarillo, fases_orig[1].state),
        traci.trafficlight.Phase(g_jp, fases_orig[2].state),
        traci.trafficlight.Phase(amarillo, fases_orig[3].state),
    ]
    nuevo_prog = traci.trafficlight.Logic(
        programID=base_logic.programID,
        type=base_logic.type,
        currentPhaseIndex=0,
        phases=nuevas_fases,
    )
    conn.trafficlight.setProgramLogic(tl_id, nuevo_prog)
    conn.trafficlight.setPhase(tl_id, 0)


def ejecutar_corrida_comparativa(
    dir_sumo: Path,
    df_aforo: pd.DataFrame,
    escenario: str,
    periodo: str,
    semilla: int,
    modo_control: str = "fijo",  # "fijo" | "adaptativo_ml" | "adaptativo_reactivo"
    ruta_modelo: Path | None = None,
    modo_reparto: str = "individual_ciclo_comun",
    ventana_s: int = 900,
    k_cola: float = 0.0,
    limpiar_temp: bool = True,
) -> tuple[dict, pd.DataFrame]:
    """
    Ejecuta una corrida completa (3 h) bajo semáforo Tiempo Fijo o Adaptativo ML (SVR)
    con la MISMA semilla Poisson (evaluación estrictamente pareada).

    Retorna:
      - resumen_corrida: diccionario con espera promedio, P95, timeLoss, CO2, combustible y vehículos.
      - df_log_control: registro cada 5 min de predicciones SVR y tiempos de verde asignados.
    """
    net_path = dir_sumo / "jp_aviacion.net.xml"
    paraderos_path = dir_sumo / "paraderos.add.xml"
    if not net_path.exists() or not paraderos_path.exists():
        compilar_red_sumo(dir_sumo)

    modelo_pipe = None
    if modo_control == "adaptativo_ml":
        assert ruta_modelo is not None and ruta_modelo.exists(), f"Modelo no encontrado: {ruta_modelo}"
        artefacto = joblib.load(ruta_modelo)
        modelo_pipe = artefacto["pipeline"]

    import os as _os
    mod_tag = f"_{ruta_modelo.stem}" if (modo_control == "adaptativo_ml" and ruta_modelo is not None) else ""
    tag_run = f"eval_{modo_control}{mod_tag}_{escenario.lower()}_{periodo}_s{semilla}_p{_os.getpid()}"
    rou_xml, duracion_s = construir_demanda_desde_aforo(df_aforo, periodo=periodo, dia_semana=escenario)
    rou_name = f"demanda_{tag_run}.rou.xml"
    rou_path = dir_sumo / rou_name
    rou_path.write_text(rou_xml, encoding="utf-8")

    tripinfo_rel = f"salidas/tripinfo_{tag_run}.xml"
    cfg_xml = f"""<configuration>
    <input>
        <net-file value="jp_aviacion.net.xml"/>
        <route-files value="{rou_name}"/>
        <additional-files value="paraderos.add.xml"/>
    </input>
    <output>
        <tripinfo-output value="{tripinfo_rel}"/>
        <tripinfo-output.write-unfinished value="true"/>
    </output>
    <processing>
        <device.emissions.probability value="1.0"/>
    </processing>
    <time>
        <begin value="0"/>
        <end value="{duracion_s}"/>
    </time>
    <random_number>
        <seed value="{semilla}"/>
    </random_number>
</configuration>
"""
    cfg_path = dir_sumo / f"sim_{tag_run}.sumocfg"
    cfg_path.write_text(cfg_xml, encoding="utf-8")

    accesos_edges = {
        "JP_BAJA_EO":  ["jp_baja_norte_2"],
        "JP_SUBE_OE":  ["jp_sube_sur"],
        "AVI_IZQ_OE":  ["avi_izq_in"],
        "AVI_DER_EO":  ["avi_der_in"],
    }
    upstream_edges = ["jp_baja_norte_1", "salida_tunel_teatro"]
    puente_edges = ["puente_a_der", "puente_a_izq"]

    tc = traci.constants
    sub_vars_acc = [
        tc.LAST_STEP_VEHICLE_ID_LIST,
        tc.LAST_STEP_OCCUPANCY,
        tc.LAST_STEP_MEAN_SPEED,
        tc.LAST_STEP_VEHICLE_HALTING_NUMBER,
        tc.VAR_WAITING_TIME,
    ]

    sumo_cmd = [
        sumolib.checkBinary("sumo"),
        "-c", str(cfg_path),
        "--no-step-log", "true",
        "--no-warnings", "true",
    ]
    label = f"ctrl_{tag_run}"
    traci.start(sumo_cmd, label=label)
    conn = traci.getConnection(label)

    for edges in accesos_edges.values():
        for e in edges:
            conn.edge.subscribe(e, sub_vars_acc)
    for e in upstream_edges:
        conn.edge.subscribe(e, [tc.LAST_STEP_VEHICLE_ID_LIST, tc.LAST_STEP_VEHICLE_HALTING_NUMBER])
    for e in puente_edges:
        conn.edge.subscribe(e, [tc.LAST_STEP_OCCUPANCY])

    def _nuevo_acum():
        return {
            acc: {"veh_vistos": {}, "speed_sum": 0.0, "occ_sum": 0.0, "halt_sum": 0.0, "wait_sum": 0.0, "steps": 0}
            for acc in accesos_edges
        }

    acum = _nuevo_acum()
    puente_occ_sum = 0.0
    puente_steps = 0
    up_halt_sum = 0.0
    up_veh_vistos: dict[str, str] = {}
    hist_ucp: dict[str, list[float]] = {acc: [] for acc in ACCESOS_CONTROLADOS}
    log_control = []
    pendiente_tiempos = None
    fase_prev = conn.trafficlight.getPhase("J_IZQ")

    hora_base_min = {
        "dia_completo": 6 * 60 + 30,
        "manana": 6 * 60 + 30,
        "mediodia": 12 * 60,
        "tarde_noche": 17 * 60,
    }[periodo]

    try:
        for step in range(1, duracion_s + 1):
            conn.simulationStep()
            subs = conn.edge.getAllSubscriptionResults()

            # Aplicar nuevo plan exactamente al iniciar la fase 0 (sin cortar ni reiniciar fases a medias)
            if pendiente_tiempos is not None:
                fase_act = conn.trafficlight.getPhase("J_IZQ")
                if fase_prev == 3 and fase_act == 0:
                    for tl_id in ("J_IZQ", "J_DER"):
                        _, g_avi, g_jp = pendiente_tiempos[tl_id]
                        _aplicar_programa_semaforo(conn, tl_id, g_avi=g_avi, g_jp=g_jp)
                    pendiente_tiempos = None
                fase_prev = fase_act
            elif modo_control in ("adaptativo_ml", "adaptativo_reactivo"):
                fase_prev = conn.trafficlight.getPhase("J_IZQ")

            for acc, edges in accesos_edges.items():
                st = acum[acc]
                occ_step = spd_step = halt_step = wait_step = 0.0
                for e in edges:
                    d = subs[e]
                    for vid in d[tc.LAST_STEP_VEHICLE_ID_LIST]:
                        if vid not in st["veh_vistos"]:
                            st["veh_vistos"][vid] = _inferir_vtype(vid)
                    occ_step += d[tc.LAST_STEP_OCCUPANCY] * 100.0
                    spd_step += d[tc.LAST_STEP_MEAN_SPEED]
                    halt_step += d[tc.LAST_STEP_VEHICLE_HALTING_NUMBER]
                    wait_step += d[tc.VAR_WAITING_TIME]
                n_e = len(edges)
                st["occ_sum"] += occ_step / n_e
                st["speed_sum"] += spd_step / n_e
                st["halt_sum"] += halt_step
                st["wait_sum"] += wait_step
                st["steps"] += 1

            puente_occ_sum += sum(subs[e][tc.LAST_STEP_OCCUPANCY] * 100.0 for e in puente_edges) / len(puente_edges)
            puente_steps += 1
            for e in upstream_edges:
                d_up = subs[e]
                up_halt_sum += d_up[tc.LAST_STEP_VEHICLE_HALTING_NUMBER]
                for vid in d_up[tc.LAST_STEP_VEHICLE_ID_LIST]:
                    if vid not in up_veh_vistos:
                        up_veh_vistos[vid] = _inferir_vtype(vid)

            if step % ventana_s == 0:
                inicio_s = step - ventana_s
                minuto_dia = hora_base_min + inicio_s // 60
                hora_str = f"{minuto_dia // 60:02d}:{minuto_dia % 60:02d}"
                up_ucp = sum(VTYPE_UCP.get(vt, 1.0) for vt in up_veh_vistos.values())
                puente_occ_med = puente_occ_sum / max(puente_steps, 1)
                up_halt_med = up_halt_sum / max(puente_steps, 1)

                filas_feat = []
                cargas_act = {}
                for acc in ACCESOS_CONTROLADOS:
                    st = acum[acc]
                    conteos = {vt: 0 for vt in VTYPE_UCP}
                    for vt in st["veh_vistos"].values():
                        if vt in conteos:
                            conteos[vt] += 1
                    n_tot = sum(conteos.values())
                    n_buses = conteos["corredor"] + conteos["bus_aviacion"]
                    carga_ucp = sum(conteos[vt] * VTYPE_UCP[vt] for vt in conteos)
                    cargas_act[acc] = carga_ucp

                    hist = hist_ucp[acc]
                    lag1 = hist[-1] if len(hist) >= 1 else carga_ucp
                    lag2 = hist[-2] if len(hist) >= 2 else lag1
                    hist.append(carga_ucp)

                    n_steps = max(st["steps"], 1)
                    filas_feat.append({
                        "carga_ucp": carga_ucp,
                        "carga_ucp_lag1": lag1,
                        "carga_ucp_lag2": lag2,
                        "delta_ucp": carga_ucp - lag1,
                        "ucp_media_45m": (carga_ucp + lag1 + lag2) / 3.0,
                        "vel_media_kmh": (st["speed_sum"] / n_steps) * 3.6,
                        "ocupacion_pct": st["occ_sum"] / n_steps,
                        "cola_detenidos_med": st["halt_sum"] / n_steps,
                        "espera_acum_med_s": st["wait_sum"] / n_steps,
                        "n_total": n_tot,
                        "n_buses": n_buses,
                        "n_moto": conteos["moto"],
                        "prop_pesados": (n_buses + conteos["camion"]) / max(n_tot, 1),
                        "puente_ocupacion_pct": puente_occ_med,
                        "upstream_jp_ucp": up_ucp,
                        "hora_sin": float(np.sin(2.0 * np.pi * minuto_dia / 1440.0)),
                        "hora_cos": float(np.cos(2.0 * np.pi * minuto_dia / 1440.0)),
                        "acceso": acc,
                    })

                if modo_control in ("adaptativo_ml", "adaptativo_reactivo"):
                    if modo_control == "adaptativo_ml" and modelo_pipe is not None:
                        df_x = pd.DataFrame(filas_feat)[ALL_FEATURES]
                        preds = modelo_pipe.predict(df_x)
                        pred_map = {acc: max(1.0, float(p)) for acc, p in zip(ACCESOS_CONTROLADOS, preds)}
                    else:
                        # Modo reactivo (sin ML): asume que los próximos 5 min tendrán la misma carga UCP actual
                        pred_map = {acc: max(1.0, float(cargas_act[acc])) for acc in ACCESOS_CONTROLADOS}
                    colas_map = {f["acceso"]: f["cola_detenidos_med"] for f in filas_feat}
                    # Sumar cola aguas arriba de JP E->O para medir los 500 m completos al igual que los otros 3 accesos
                    colas_map["JP_BAJA_EO"] += up_halt_med
                    tiempos = calcular_tiempos_semaforo(
                        pred_map, colas_act=colas_map, k_cola=k_cola, ventana_s=ventana_s
                    )
                    pendiente_tiempos = tiempos

                    log_control.append({
                        "escenario": escenario,
                        "periodo": periodo,
                        "semilla": semilla,
                        "hora_reloj": hora_str,
                        "inicio_s": inicio_s,
                        "pred_jp_baja": round(pred_map["JP_BAJA_EO"], 1),
                        "pred_jp_sube": round(pred_map["JP_SUBE_OE"], 1),
                        "pred_avi_izq": round(pred_map["AVI_IZQ_OE"], 1),
                        "pred_avi_der": round(pred_map["AVI_DER_EO"], 1),
                        "ciclo_s": tiempos["J_IZQ"][0],
                        "j_izq_verde_avi": tiempos["J_IZQ"][1],
                        "j_izq_verde_jp": tiempos["J_IZQ"][2],
                        "j_der_verde_avi": tiempos["J_DER"][1],
                        "j_der_verde_jp": tiempos["J_DER"][2],
                    })

                acum = _nuevo_acum()
                puente_occ_sum = 0.0
                puente_steps = 0
                up_halt_sum = 0.0
                up_veh_vistos = {}
    finally:
        conn.close()

    # Leer métricas individuales de tripinfo
    trip_path = dir_sumo / tripinfo_rel
    waits, losses, co2s, fuels = [], [], [], []
    if trip_path.exists():
        root = ET.parse(trip_path).getroot()
        for t in root.findall("tripinfo"):
            waits.append(float(t.attrib["waitingTime"]))
            losses.append(float(t.attrib["timeLoss"]))
            em = t.find("emissions")
            if em is not None:
                co2s.append(float(em.attrib.get("CO2_abs", 0.0)))
                fuels.append(float(em.attrib.get("fuel_abs", 0.0)))

    waits_arr = np.array(waits, dtype=float)
    losses_arr = np.array(losses, dtype=float)
    resumen = {
        "escenario": escenario,
        "periodo": periodo,
        "semilla": semilla,
        "modo_control": modo_control,
        "vehiculos": len(waits),
        "espera_media_s": round(float(waits_arr.mean()), 2) if len(waits) else 0.0,
        "espera_p95_s": round(float(np.percentile(waits_arr, 95)), 2) if len(waits) else 0.0,
        "demora_media_s": round(float(losses_arr.mean()), 2) if len(losses) else 0.0,
        "espera_total_horas": round(float(waits_arr.sum() / 3600.0), 2),
        "co2_kg": round(float(sum(co2s) / 1e6), 2),
        "combustible_L": round(float(sum(fuels) / 750_000.0), 2),
    }

    if limpiar_temp:
        for p in [rou_path, cfg_path, trip_path]:
            if p.exists():
                p.unlink()

    return resumen, pd.DataFrame(log_control)


def _worker_evaluacion_15min(args: tuple) -> tuple[dict, pd.DataFrame]:
    dir_sumo_str, escenario, semilla, protocolo, modo_control, ruta_modelo_str = args
    df_aforo = construir_dataframe_dia_continuo()
    res, df_log = ejecutar_corrida_comparativa(
        dir_sumo=Path(dir_sumo_str),
        df_aforo=df_aforo,
        escenario=escenario,
        periodo="dia_completo",
        semilla=semilla,
        modo_control=modo_control,
        ruta_modelo=Path(ruta_modelo_str) if ruta_modelo_str else None,
        ventana_s=900,
        k_cola=0.0,
        limpiar_temp=True,
    )
    res["protocolo"] = protocolo
    if not df_log.empty:
        df_log["protocolo"] = protocolo
    return res, df_log


ESCENARIOS_CONTINUOS = [
    "Base_Jueves",
    "Demanda_Baja",
    "Demanda_Alta",
    "Estres_Tunel",
    "Estres_Buses",
    "Estres_Evento_SanBorja",
]


def evaluar_protocolos_15min(
    dir_sumo: Path,
    dir_models: Path,
    dir_data: Path,
    semillas: list[int] | None = None,
    protocolos: list[str] | None = None,
    max_workers: int = 6,
    max_runs: int | None = None,
    reanudar: bool = True,
) -> pd.DataFrame:
    """
    Evaluación pareada de 5 protocolos sobre jornadas continuas (13.5 h, bloques de 15 min)
    en los 6 escenarios (3 cotidianos + 3 atípicos) con guardado incremental en CSV:
      - fijo:   Tiempo Fijo (42/42 s, ciclo 90 s)
      - sin_ml: Adaptativo sin ML (reactivo, usa UCP del bloque actual)
      - ml_hgb: Adaptativo + HistGradientBoosting (LightGBM)
      - ml_rf:  Adaptativo + Random Forest
      - ml_svr: Adaptativo + SVR (RBF)
    """
    compilar_red_sumo(dir_sumo)
    semillas = semillas or [301, 302, 303, 304, 305]

    mapa_prot = {
        "fijo":   ("fijo", None),
        "sin_ml": ("adaptativo_reactivo", None),
        "ml_hgb": ("adaptativo_ml", str(dir_models / "modelo_hgb_15m.joblib")),
        "ml_rf":  ("adaptativo_ml", str(dir_models / "modelo_rf_15m.joblib")),
        "ml_svr": ("adaptativo_ml", str(dir_models / "modelo_svr_15m.joblib")),
    }
    prots_sel = protocolos or list(mapa_prot.keys())

    dir_data.mkdir(parents=True, exist_ok=True)
    csv_eval = dir_data / "evaluacion_pareada_15min.csv"

    df_prev = pd.read_csv(csv_eval) if (reanudar and csv_eval.exists()) else pd.DataFrame()
    hechas = set()
    if not df_prev.empty:
        for _, r in df_prev.iterrows():
            hechas.add((str(r["escenario"]), int(r["semilla"]), str(r["protocolo"])))

    tareas = []
    for sem in semillas:
        for esc in ESCENARIOS_CONTINUOS:
            for prot in prots_sel:
                if (esc, sem, prot) not in hechas:
                    modo, r_mod = mapa_prot[prot]
                    tareas.append((str(dir_sumo), esc, sem, prot, modo, r_mod))

    total_pend = len(tareas)
    if max_runs is not None and len(tareas) > max_runs:
        tareas = tareas[:max_runs]

    t0 = time.time()
    print(f"Ejecutando lote de {len(tareas)} jornadas (pendientes totales: {total_pend}, ya guardadas: {len(hechas)})...", flush=True)
    resumenes = []
    completadas = 0

    def _guardar_parcial() -> pd.DataFrame:
        df_n = pd.DataFrame(resumenes)
        df_all = pd.concat([df_prev, df_n], ignore_index=True) if not df_prev.empty else df_n
        df_all = df_all.drop_duplicates(
            subset=["escenario", "semilla", "protocolo"], keep="last"
        ).sort_values(["escenario", "semilla", "protocolo"]).reset_index(drop=True)
        df_all.to_csv(csv_eval, index=False, encoding="utf-8")
        return df_all

    if tareas:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futuros = {pool.submit(_worker_evaluacion_15min, t): t for t in tareas}
            for fut in as_completed(futuros):
                res, _ = fut.result()
                resumenes.append(res)
                completadas += 1
                _guardar_parcial()
                print(
                    f"  [{completadas}/{len(tareas)} | {time.time() - t0:.1f}s] "
                    f"{res['escenario']} s{res['semilla']} {res['protocolo']} -> espera={res['espera_media_s']:.2f}s",
                    flush=True,
                )
        df_eval = _guardar_parcial()
    else:
        df_eval = df_prev

    print(f"Evaluación guardada en {csv_eval} | Total filas: {len(df_eval)} ({time.time() - t0:.1f}s)", flush=True)
    return df_eval


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--semillas", type=int, nargs="+", default=[301, 302, 303, 304, 305])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-runs", type=int, default=None)
    args = parser.parse_args()

    raiz = Path(__file__).resolve().parents[1]
    df_ev = evaluar_protocolos_15min(
        dir_sumo=raiz / "sumo",
        dir_models=raiz / "models",
        dir_data=raiz / "data",
        semillas=args.semillas,
        max_workers=args.workers,
        max_runs=args.max_runs,
        reanudar=True,
    )
    piv = df_ev.pivot_table(index="escenario", columns="protocolo", values="espera_media_s", aggfunc="mean")
    print("\nEspera media (s) por escenario y protocolo:")
    print(piv.round(2).to_string())

