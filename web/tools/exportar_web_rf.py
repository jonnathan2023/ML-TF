"""
exportar_web_rf.py — Regenera data/datos_simulacion_web.json con los resultados finales del repo.

Diferencias con src/exportar_web_json.py (que apunta a una carpeta local de otra PC):
  - KPIs del día completo: promedio de las 3 semillas (301–303) de data/evaluacion_pareada_15min.csv,
    los 5 protocolos (fijo, sin_ml, ml_rf, ml_hgb, ml_svr).
  - El controlador "con_ml" es el ganador en SUMO: Random Forest (models/modelo_rf_15m.joblib).
  - Graba clips de fijo, sin ML (persistencia) y con ML para los 6 escenarios (semilla 301).

Reutiliza las funciones de src/exportar_web_json.py, así que no hay que tocar src/.
Uso (desde la raíz del repo, con SUMO instalado):
    python web/tools/exportar_web_rf.py
    python web/tools/json_a_js.py
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))

import exportar_web_json as ex  # noqa: E402
from aforo_oficial import construir_dataframe_dia_continuo  # noqa: E402

RUTA_RF = str(RAIZ / "models" / "modelo_rf_15m.joblib")
SEMILLA_CLIP = 301
MODELO_CTRL = "Random Forest"

# (escenario, inicio y fin del clip en segundos desde las 06:30)
CLIPS = [
    ("Base_Jueves", 3600, 3780),              # 07:30 punta mañana
    ("Demanda_Baja", 3600, 3780),             # 07:30
    ("Demanda_Alta", 3600, 3780),             # 07:30
    ("Estres_Tunel", 4500, 4680),             # 07:45 pleno desvío del túnel
    ("Estres_Buses", 39600, 39780),           # 17:30 contingencia de buses (14:00–20:00)
    ("Estres_Evento_SanBorja", 41400, 41580), # 18:00 evento masivo (15:00–20:00)
]

PROTOCOLOS = {"fijo": "fijo", "sin_ml": "sin_ml", "con_ml": "ml_rf", "hgb": "ml_hgb", "svr": "ml_svr"}


def _grabador_con_ids():
    """
    Copia de ex._grabar_clip_worker que además guarda un id numérico por vehículo en cada cuadro:
    [x, y, ángulo, tipo, id]. Sin id, la web tenía que adivinar qué vehículo es cuál entre segundos
    y a veces los cruzaba (autos que se intercambian o giran solos). Se arma desde el código de src/
    para no duplicarlo; si esa línea cambia en src/, falla aquí con un mensaje claro.
    """
    import inspect
    import textwrap

    src = textwrap.dedent(inspect.getsource(ex._grabar_clip_worker))
    viejo = "veh_list.append([round(x, 1), round(y, 1), int(round(ang)), _inferir_vtype(vid)])"
    nuevo = "veh_list.append([round(x, 1), round(y, 1), int(round(ang)), _inferir_vtype(vid), _ids.setdefault(vid, len(_ids))])"
    if src.count(viejo) != 1:
        raise RuntimeError("src/exportar_web_json.py cambió: revisar _grabador_con_ids en web/tools/exportar_web_rf.py")
    src = src.replace(viejo, nuevo).replace("def _grabar_clip_worker(", "def _grabar_clip_worker_ids(", 1)
    src = src.replace("    frames = []\n", "    frames = []\n    _ids = {}\n", 1)
    espacio = dict(vars(ex))
    exec(compile(src, ex.__file__, "exec"), espacio)
    fn = espacio["_grabar_clip_worker_ids"]
    fn.__globals__["joblib"] = ex.joblib
    return fn, espacio


_GRABAR, _ESPACIO = _grabador_con_ids()


class _Persistencia:
    """Adaptativo sin ML: supone que el siguiente bloque trae la misma carga UCP que el actual."""

    def predict(self, df):
        return df["carga_ucp"].to_numpy()


def _worker(args):
    """Envuelve el grabador de src/: 'sin_ml' corre el mismo lazo adaptativo con persistencia."""
    esc, modo, ruta, semilla, c_ini, c_fin, cx, cy = args
    if modo == "sin_ml":
        original = _ESPACIO["joblib"]
        _ESPACIO["joblib"] = SimpleNamespace(load=lambda _p: {"pipeline": _Persistencia()})
        try:
            _, _, frames, _ = _GRABAR((esc, "con_ml", "persistencia", semilla, c_ini, c_fin, cx, cy))
        finally:
            _ESPACIO["joblib"] = original  # el proceso se reutiliza para otras tareas
        return esc, modo, frames
    _, _, frames, _ = _GRABAR(args)
    return esc, modo, frames


def _kpis(df: pd.DataFrame, esc: str) -> dict:
    sub = df[df["escenario"] == esc]
    k = {}
    for clave, prot in PROTOCOLOS.items():
        r = sub[sub["protocolo"] == prot]
        k[clave] = {
            "vehiculos": int(round(r["vehiculos"].mean())),
            "espera_media_s": round(float(r["espera_media_s"].mean()), 2),
            "espera_p95_s": round(float(r["espera_p95_s"].mean()), 2),
            "demora_media_s": round(float(r["demora_media_s"].mean()), 2),
            "co2_kg": round(float(r["co2_kg"].mean()), 1),
            "combustible_L": round(float(r["combustible_L"].mean()), 1),
            "n_semillas": int(r["semilla"].nunique()),
        }
    f, s, m = (k[x]["espera_media_s"] for x in ("fijo", "sin_ml", "con_ml"))
    k["lgbm"] = k["hgb"]  # clave histórica que lee la web
    k["mejora_ml_vs_fijo_pct"] = round((1 - m / f) * 100, 2)
    k["mejora_sin_ml_vs_fijo_pct"] = round((1 - s / f) * 100, 2)
    k["mejora_ml_vs_sin_ml_pct"] = round((1 - m / s) * 100, 2)
    return k


def main() -> None:
    t0 = time.perf_counter()
    net_path = RAIZ / "sumo" / "jp_aviacion.net.xml"
    if not net_path.exists():
        ex.compilar_red_sumo(RAIZ / "sumo")
    geom, cx, cy = ex._extraer_geometria(net_path)
    df_ev = pd.read_csv(RAIZ / "data" / "evaluacion_pareada_15min.csv")

    tareas = [(esc, modo, RUTA_RF if modo == "con_ml" else None, SEMILLA_CLIP, a, b, cx, cy)
              for esc, a, b in CLIPS for modo in ("fijo", "sin_ml", "con_ml")]
    clips: dict[str, dict] = {}
    print(f"Grabando {len(tareas)} clips (3 min c/u, semilla {SEMILLA_CLIP})...", flush=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        for fut in as_completed([pool.submit(_worker, t) for t in tareas]):
            esc, modo, frames = fut.result()
            clips.setdefault(esc, {})[modo] = frames
            print(f"  {esc:24s} {modo:7s} {len(frames)} cuadros · {time.perf_counter() - t0:.0f}s", flush=True)

    df_cont = construir_dataframe_dia_continuo()
    m1 = df_cont[df_cont["movimiento"] == "MOV1_AUXILIAR_JP_EO"].sort_values("minuto_dia")
    serie_base = [{"hora": str(r["hora_inicio"]), "fuente": str(r["fuente_dato"]),
                   "ucp_mov1": round(float(r["ucp_15min"]), 1), "veh_mov1": int(r["total_15min"])}
                  for _, r in m1.iterrows()]

    desc = {
        "Base_Jueves": ("Jueves Base (Normal)", "Día laborable típico calibrado al aforo oficial (06:30–20:00)."),
        "Demanda_Baja": ("Demanda Baja (Fluido)", "Fin de semana o feriado con menor flujo vehicular."),
        "Demanda_Alta": ("Demanda Alta (Congestionado)", "Viernes / quincena con alta presión en ambos ejes."),
        "Estres_Tunel": ("Estrés 1: Desvío del Túnel", "Incidente de 4 h (07:30–11:30) que desvía autos a JP auxiliar."),
        "Estres_Buses": ("Estrés 2: Sobrecarga de Buses", "Contingencia de 6 h (14:00–20:00) en Estación La Cultura y Corredor Rojo."),
        "Estres_Evento_SanBorja": ("Estrés 3: Evento San Borja", "Evento masivo de 5 h (15:00–20:00) en Teatro Nacional / La Rambla."),
    }
    escenarios = {}
    for esc, (titulo, descripcion) in desc.items():
        escenarios[esc] = {
            "titulo": titulo, "descripcion": descripcion,
            "tipo": "normal" if esc in ("Base_Jueves", "Demanda_Baja", "Demanda_Alta") else "atipico",
            "kpis": _kpis(df_ev, esc),
            "tiene_clip_vivo": esc in clips,
            "clip_vivo": clips.get(esc, {}),
        }

    pesos = {"Base_Jueves": 180, "Demanda_Alta": 80, "Demanda_Baja": 55,
             "Estres_Tunel": 17, "Estres_Buses": 17, "Estres_Evento_SanBorja": 16}

    def anual(key: str) -> dict:
        K = {e: escenarios[e]["kpis"][key] for e in pesos}
        return {
            "espera_horas": round(sum(K[e]["vehiculos"] * K[e]["espera_media_s"] * d for e, d in pesos.items()) / 3600, 0),
            "demora_horas": round(sum(K[e]["vehiculos"] * K[e]["demora_media_s"] * d for e, d in pesos.items()) / 3600, 0),
            "co2_ton": round(sum(K[e]["co2_kg"] * d for e, d in pesos.items()) / 1000, 1),
            "combustible_L": round(sum(K[e]["combustible_L"] * d for e, d in pesos.items()), 0),
        }

    an = {k: anual(k) for k in ("fijo", "sin_ml", "con_ml", "hgb", "svr")}
    resta = lambda a, b: {"espera_horas": round(a["espera_horas"] - b["espera_horas"], 0),  # noqa: E731
                          "co2_ton": round(a["co2_ton"] - b["co2_ton"], 1),
                          "combustible_L": round(a["combustible_L"] - b["combustible_L"], 0)}
    payload = {
        "metadata": {
            "proyecto": "Semáforo Predictivo–Adaptativo ML — Javier Prado × Aviación (San Borja)",
            "estado": "final_3_semillas_301_303",
            "nota": "KPIs: promedio de 3 semillas (301–303) por escenario, data/evaluacion_pareada_15min.csv. "
                    f"Clips: semilla {SEMILLA_CLIP}, controlador {MODELO_CTRL}.",
            "ventana_control_min": 15,
            "modelo_ganador": MODELO_CTRL,
            "semillas": [301, 302, 303],
            "semilla_clip": SEMILLA_CLIP,
            "fps_clip": 1,
        },
        "geometria": geom,
        "curva_diurna_base_15min": serie_base,
        "resumen_anual": {
            **an,
            "ahorro_total_ml_vs_fijo": resta(an["fijo"], an["con_ml"]),
            "ahorro_adicional_puro_ml": resta(an["sin_ml"], an["con_ml"]),
        },
        "escenarios": escenarios,
    }
    out = RAIZ / "data" / "datos_simulacion_web.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"OK {out} ({out.stat().st_size / 1048576:.2f} MB) en {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
