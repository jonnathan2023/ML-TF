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

    pareado = [{k: num(v) for k, v in r.items()} for r in leer(d / "resumen_estadistico_pareado.csv")]
    impacto = [{k: num(v) for k, v in r.items()} for r in leer(d / "resumen_impacto_economico.csv")]
    modelos = [{k: num(v) for k, v in r.items()} for r in leer(d / "resultados_modelos_ml.csv")]
    importancia = [{k: num(v) for k, v in r.items()} for r in leer(d / "importancia_variables_ml.csv")]

    # Aforo oficial San Borja: total por movimiento cada 15 min
    aforo = defaultdict(list)
    for r in leer(d / "aforo_oficial_san_borja_15min.csv"):
        aforo[r["movimiento"]].append({
            "h": r["hora_inicio"], "autos": int(r["AU"]) + int(r["CA"]), "buses": int(r["OM"]) + int(r["MI"]),
            "motos": int(r["MTL"]), "otros": int(r["CR"]) + int(r["BI"]) + int(r["OTRO"]),
            "total": int(r["total_15min"]), "ucp": float(r["ucp_15min"])})

    # Simulación base (jueves, semilla 42): vehículos por acceso cada 5 min
    sim = defaultdict(list)
    for r in leer(d / "simulacion_base_jueves_5min.csv"):
        sim[r["acceso"]].append({
            "h": r["hora_reloj"], "autos": int(r["n_auto"]) + int(r["n_camioneta"]),
            "buses": int(r["n_corredor"]) + int(r["n_bus_aviacion"]), "motos": int(r["n_moto"]),
            "camiones": int(r["n_camion"]), "ucp": float(r["carga_ucp"]), "kmh": float(r["vel_media_kmh"]),
            "cola": float(r["cola_detenidos_med"])})

    # Predicción del modelo ganador vs carga real (una corrida de prueba)
    pred = defaultdict(list)
    for r in leer(d / "predicciones_test_ml.csv"):
        if r["split"] == "Test_Estandar" and r["escenario"] == "Base_Jueves" and r["periodo"] == "manana":
            if not pred or r["semilla"] == next(iter(pred.values()))[0]["semilla"]:
                pred[r["acceso"]].append({"semilla": r["semilla"], "h": r["hora_reloj"],
                                          "real": float(r["carga_ucp_t1"]), "svr": float(r["pred_ganador"]),
                                          "persistencia": float(r["pred_persistencia"])})

    out = {"pareado": pareado, "impacto": impacto, "modelos": modelos, "importancia": importancia,
           "aforo": aforo, "sim_base": sim, "prediccion": pred}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("// Generado por web/tools/csv_a_web.py — no editar a mano\nwindow.RESULTADOS = "
                     + json.dumps(out, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"OK {a.out} ({a.out.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
