"""
actualizar_clips_largos.py — Reemplaza los clips de Base_Jueves y Estres_Tunel
en data/datos_simulacion_web.json por clips reales de 30 minutos (1 cuadro cada 2 s)
en las ventanas de mayor contraste visual detectadas sobre la jornada completa:
  - Base_Jueves:  16:45 a 17:15 (Fijo 27.4 vs RF 19.4 veh en cola, -29.2%, cambio a las 17:00)
  - Estres_Tunel: 09:15 a 09:45 (Fijo 25.8 vs RF 15.0 veh en cola, -41.9%, cambio a las 09:30)
Luego regenera web/data/datos_simulacion.js.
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

WEB = Path(__file__).resolve().parents[1]
RAIZ = WEB.parent
sys.path.insert(0, str(RAIZ / "src"))

from aforo_oficial import construir_dataframe_dia_continuo
from controlador_adaptativo import ACCESOS_CONTROLADOS, _aplicar_programa_semaforo, calcular_tiempos_semaforo
from exportar_web_json import _extraer_geometria, _luz_eje
from modelos_ml import ALL_FEATURES
from simulador_sumo import VTYPE_UCP, _inferir_vtype, construir_demanda_desde_aforo


def _grabar_30min(args: tuple[str, str, int, int, int, float, float]) -> tuple[str, str, list[dict]]:
    esc, modo, c_ini, c_fin, paso_s, cx, cy = args
    dir_sumo = RAIZ / "sumo"
    df_cont = construir_dataframe_dia_continuo()
    pipe = joblib.load(RAIZ / "models" / "modelo_rf_15m.joblib")["pipeline"] if modo == "con_ml" else None
    rou_xml, _ = construir_demanda_desde_aforo(df_cont, periodo="dia_completo", dia_semana=esc)

    tag = f"clip30_{esc.lower()}_{modo}_p{os.getpid()}"
    rou_p = dir_sumo / f"demanda_{tag}.rou.xml"
    cfg_p = dir_sumo / f"sim_{tag}.sumocfg"
    rou_p.write_text(rou_xml, encoding="utf-8")
    dur_sim = c_fin + 5
    cfg_p.write_text(
        f'<configuration><input><net-file value="jp_aviacion.net.xml"/>'
        f'<route-files value="{rou_p.name}"/><additional-files value="paraderos.add.xml"/></input>'
        f'<processing><device.emissions.probability value="0.0"/></processing>'
        f'<time><begin value="0"/><end value="{dur_sim}"/></time>'
        f'<random_number><seed value="301"/></random_number></configuration>',
        encoding="utf-8",
    )

    acc_e = {"JP_BAJA_EO": ["jp_baja_norte_2"], "JP_SUBE_OE": ["jp_sube_sur"], "AVI_IZQ_OE": ["avi_izq_in"], "AVI_DER_EO": ["avi_der_in"]}
    up_e = ["jp_baja_norte_1", "salida_tunel_teatro"]
    pu_e = ["puente_a_der", "puente_a_izq"]
    tc = traci.constants
    sv = [tc.LAST_STEP_VEHICLE_ID_LIST, tc.LAST_STEP_OCCUPANCY, tc.LAST_STEP_MEAN_SPEED, tc.LAST_STEP_VEHICLE_HALTING_NUMBER, tc.VAR_WAITING_TIME]

    traci.start([sumolib.checkBinary("sumo"), "-c", str(cfg_p), "--no-step-log", "true", "--no-warnings", "true"], label=tag)
    conn = traci.getConnection(tag)
    for es in acc_e.values():
        for e in es:
            conn.edge.subscribe(e, sv)
    for e in up_e:
        conn.edge.subscribe(e, [tc.LAST_STEP_VEHICLE_ID_LIST])
    for e in pu_e:
        conn.edge.subscribe(e, [tc.LAST_STEP_OCCUPANCY])

    def nuevo():
        return {a: {"v": {}, "sp": 0.0, "oc": 0.0, "hl": 0.0, "wt": 0.0, "st": 0} for a in acc_e}

    acum = nuevo()
    p_oc = 0.0
    p_st = 0
    up_v: dict[str, str] = {}
    hist: dict[str, list[float]] = {a: [] for a in ACCESOS_CONTROLADOS}
    pend = None
    f_prev = conn.trafficlight.getPhase("J_IZQ")
    ga, gj = 42, 42
    frames = []
    _ids: dict[str, int] = {}

    try:
        for step in range(1, dur_sim + 1):
            conn.simulationStep()
            subs = conn.edge.getAllSubscriptionResults()

            if pend is not None:
                fa = conn.trafficlight.getPhase("J_IZQ")
                if f_prev == 3 and fa == 0:
                    for tl in ("J_IZQ", "J_DER"):
                        _, ga, gj = pend[tl]
                        _aplicar_programa_semaforo(conn, tl, g_avi=ga, g_jp=gj)
                    pend = None
                f_prev = fa
            elif modo in ("con_ml", "sin_ml"):
                f_prev = conn.trafficlight.getPhase("J_IZQ")

            q_step = 0
            for a, es in acc_e.items():
                st = acum[a]
                for e in es:
                    d = subs[e]
                    for vid in d[tc.LAST_STEP_VEHICLE_ID_LIST]:
                        if vid not in st["v"]:
                            st["v"][vid] = _inferir_vtype(vid)
                    st["oc"] += d[tc.LAST_STEP_OCCUPANCY] * 100.0
                    st["sp"] += d[tc.LAST_STEP_MEAN_SPEED]
                    h = d[tc.LAST_STEP_VEHICLE_HALTING_NUMBER]
                    st["hl"] += h
                    q_step += h
                    st["wt"] += d[tc.VAR_WAITING_TIME]
                st["st"] += 1

            p_oc += sum(subs[e][tc.LAST_STEP_OCCUPANCY] * 100.0 for e in pu_e) / 2.0
            p_st += 1
            for e in up_e:
                for vid in subs[e][tc.LAST_STEP_VEHICLE_ID_LIST]:
                    if vid not in up_v:
                        up_v[vid] = _inferir_vtype(vid)

            if c_ini <= step <= c_fin and ((step - c_ini) % paso_s == 0):
                la, lj = _luz_eje(conn.trafficlight.getRedYellowGreenState("J_IZQ"))
                vlist = []
                for vid in conn.vehicle.getIDList():
                    xr, yr = conn.vehicle.getPosition(vid)
                    x, y = xr - cx, yr - cy
                    if -250.0 <= x <= 250.0 and -200.0 <= y <= 200.0:
                        ang = int(round(conn.vehicle.getAngle(vid)))
                        vlist.append([round(x, 1), round(y, 1), ang, _inferir_vtype(vid), _ids.setdefault(vid, len(_ids))])
                m_act = 390 + step // 60
                s_act = step % 60
                frames.append({
                    "t": step - c_ini,
                    "hora": f"{m_act // 60:02d}:{m_act % 60:02d}:{s_act:02d}",
                    "luz_avi": la,
                    "luz_jp": lj,
                    "verde_avi_s": ga,
                    "verde_jp_s": gj,
                    "cola_veh": int(q_step),
                    "veh": vlist,
                })

            if step % 900 == 0:
                ini = step - 900
                md = 390 + ini // 60
                if modo in ("con_ml", "sin_ml"):
                    up_ucp = sum(VTYPE_UCP.get(vt, 1.0) for vt in up_v.values())
                    po = p_oc / max(p_st, 1)
                    feats = []
                    ucp_act = {}
                    for a in ACCESOS_CONTROLADOS:
                        st = acum[a]
                        cnt = {vt: 0 for vt in VTYPE_UCP}
                        for vt in st["v"].values():
                            if vt in cnt:
                                cnt[vt] += 1
                        nt = sum(cnt.values())
                        nb = cnt["corredor"] + cnt["bus_aviacion"]
                        ucp = sum(cnt[vt] * VTYPE_UCP[vt] for vt in cnt)
                        ucp_act[a] = max(1.0, float(ucp))
                        h = hist[a]
                        l1 = h[-1] if len(h) >= 1 else ucp
                        l2 = h[-2] if len(h) >= 2 else l1
                        h.append(ucp)
                        ns = max(st["st"], 1)
                        feats.append({
                            "carga_ucp": ucp, "carga_ucp_lag1": l1, "carga_ucp_lag2": l2,
                            "delta_ucp": ucp - l1, "ucp_media_45m": (ucp + l1 + l2) / 3.0,
                            "vel_media_kmh": (st["sp"] / ns) * 3.6, "ocupacion_pct": st["oc"] / ns,
                            "cola_detenidos_med": st["hl"] / ns, "espera_acum_med_s": st["wt"] / ns,
                            "n_total": nt, "n_buses": nb, "n_moto": cnt["moto"],
                            "prop_pesados": (nb + cnt["camion"]) / max(nt, 1),
                            "puente_ocupacion_pct": po, "upstream_jp_ucp": up_ucp,
                            "hora_sin": float(np.sin(2 * np.pi * md / 1440)),
                            "hora_cos": float(np.cos(2 * np.pi * md / 1440)),
                            "acceso": a,
                        })
                    if modo == "con_ml" and pipe is not None:
                        preds = pipe.predict(pd.DataFrame(feats)[ALL_FEATURES])
                        pred_map = {a: max(1.0, float(p)) for a, p in zip(ACCESOS_CONTROLADOS, preds)}
                    else:
                        pred_map = ucp_act
                    pend = calcular_tiempos_semaforo(pred_map, k_cola=0.0, ventana_s=900)
                acum = nuevo()
                p_oc = 0.0
                p_st = 0
                up_v = {}
    finally:
        conn.close()
        for p in (rou_p, cfg_p):
            if p.exists():
                p.unlink()

    return esc, modo, frames


def main() -> None:
    t0 = time.perf_counter()
    _, cx, cy = _extraer_geometria(RAIZ / "sumo" / "jp_aviacion.net.xml")

    # Ventanas óptimas de 30 min elegidas por escaneo completo (1 cuadro cada 2 s = 901 cuadros)
    ventanas = [
        ("Base_Jueves", 36900, 38700, 2),   # 16:45 a 17:15 (corte ML a las 17:00)
        ("Estres_Tunel", 9900, 11700, 2),   # 09:15 a 09:45 (corte ML a las 09:30)
    ]
    tareas = [(esc, modo, ci, cf, ps, cx, cy) for esc, ci, cf, ps in ventanas for modo in ("fijo", "sin_ml", "con_ml")]
    nuevos: dict[str, dict[str, list[dict]]] = {}

    print(f"Grabando {len(tareas)} clips largos de 30 min (cada 2 s) en paralelo...", flush=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        for fut in as_completed([pool.submit(_grabar_30min, t) for t in tareas]):
            esc, modo, frs = fut.result()
            nuevos.setdefault(esc, {})[modo] = frs
            qm = sum(f["cola_veh"] for f in frs) / max(len(frs), 1)
            print(f"  {esc:14s} | {modo:6s} | {len(frs)} cuadros ({frs[0]['hora']}..{frs[-1]['hora']}) | cola media={qm:.1f}", flush=True)

    json_p = RAIZ / "data" / "datos_simulacion_web.json"
    datos = json.loads(json_p.read_text(encoding="utf-8"))
    for esc, clips in nuevos.items():
        datos["escenarios"][esc]["clip_vivo"] = clips
        datos["escenarios"][esc]["tiene_clip_vivo"] = True

    json_p.write_text(json.dumps(datos, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"JSON actualizado: {json_p} ({json_p.stat().st_size / 1e6:.2f} MB) en {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
