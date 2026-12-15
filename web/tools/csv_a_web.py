"""
csv_a_web.py — Pasa los resultados de data/*.csv a web/data/resultados.js
(secciones El cruce, ¿Cómo decide?, Resultados y Modelos).

Se vuelve a correr cuando causita actualice los CSV finales:
    python web/tools/csv_a_web.py
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]


def leer(p: Path) -> list[dict]:
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def num(x):
    try:
        v = float(x)
        return int(v) if v.is_integer() and "." not in str(x) else v
    except (TypeError, ValueError):
        return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=RAIZ / "data", type=Path)
    ap.add_argument("--out", default=RAIZ / "web/data/resultados.js", type=Path)
    a = ap.parse_args()
    d = a.data

    # Evaluación en SUMO del día completo (5 protocolos × 6 escenarios × 3 semillas, bloques de 15 min)
    pareado = [{k: num(v) for k, v in r.items()} for r in leer(d / "resumen_estadistico_15min.csv")]
    impacto = [{k: num(v) for k, v in r.items()} for r in leer(d / "resumen_impacto_15min.csv")]
    descomposicion = [{k: num(v) for k, v in r.items()} for r in leer(d / "descomposicion_anual_15min.csv")]
    modelos = [{k: num(v) for k, v in r.items()} for r in leer(d / "resultados_modelos_ml.csv")]
    importancia = [{k: num(v) for k, v in r.items()} for r in leer(d / "importancia_variables_ml.csv")]

    # Aforo de San Borja por movimiento cada 15 min, día continuo 06:30–20:00 (aforo oficial + tramos
    # imputados con PCHIP, columna fuente_dato). Si no existe el CSV continuo, usa solo el aforo oficial.
    aforo = defaultdict(list)
    f_aforo = d / "aforo_dia_continuo_15min.csv"
    if not f_aforo.exists():
        f_aforo = d / "aforo_oficial_san_borja_15min.csv"
    for r in sorted(leer(f_aforo), key=lambda r: int(float(r["minuto_dia"]))):
        aforo[r["movimiento"]].append({
            "h": r["hora_inicio"], "autos": int(float(r["AU"])) + int(float(r["CA"])), "buses": int(float(r["OM"])) + int(float(r["MI"])),
            "motos": int(float(r["MTL"])), "otros": int(float(r["CR"])) + int(float(r["BI"])) + int(float(r["OTRO"])),
            "total": int(float(r["total_15min"])), "ucp": float(r["ucp_15min"]), "fuente": r.get("fuente_dato", "aforo_oficial")})

    # Simulación base (jueves, semilla 42): vehículos por acceso cada 15 min, día completo
    sim = defaultdict(list)
    for r in leer(d / "simulacion_base_jueves_15min.csv"):
        sim[r["acceso"]].append({
            "h": r["hora_reloj"], "autos": int(r["n_auto"]) + int(r["n_camioneta"]),
            "buses": int(r["n_corredor"]) + int(r["n_bus_aviacion"]), "motos": int(r["n_moto"]),
            "camiones": int(r["n_camion"]), "ucp": float(r["carga_ucp"]), "kmh": float(r["vel_media_kmh"]),
            "cola": float(r["cola_detenidos_med"])})

    # Predicción del mejor modelo offline (menor MAE en resultados_modelos_ml.csv) vs carga real del bloque
    # siguiente (15 min), día base completo, primera semilla de prueba.
    # La clave "svr" es histórica: guarda pred_ganador, sea cual sea el modelo ganador.
    pred = defaultdict(list)
    for r in leer(d / "predicciones_test_ml.csv"):
        if r["split"] == "Test_Estandar" and r["escenario"] == "Base_Jueves":
            if not pred or r["semilla"] == next(iter(pred.values()))[0]["semilla"]:
                pred[r["acceso"]].append({"semilla": r["semilla"], "h": r["hora_reloj"],
                                          "real": float(r["carga_ucp_t1"]), "svr": float(r["pred_ganador"]),
                                          "persistencia": float(r["pred_persistencia"])})

    out = {"pareado": pareado, "impacto": impacto, "descomposicion": descomposicion, "modelos": modelos, "importancia": importancia,
           "aforo": aforo, "sim_base": sim, "prediccion": pred}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("// Generado por web/tools/csv_a_web.py — no editar a mano\nwindow.RESULTADOS = "
                     + json.dumps(out, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"OK {a.out} ({a.out.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
