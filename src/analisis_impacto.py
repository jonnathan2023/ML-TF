"""
Análisis Estadístico Pareado e Impacto Ambiental y Económico (S/)
para la comparación de 5 protocolos semafóricos sobre jornadas continuas (13.5 h, cortes cada 15 min):
  - Tiempo Fijo (42/42 s)
  - Adaptativo sin ML (reactivo, usa carga UCP del bloque actual)
  - Top 3 ML: HistGradientBoosting (LightGBM), Random Forest y SVR (RBF)

Cuantifica por separado:
  1) El beneficio total del sistema (Mejor ML vs. Tiempo Fijo)
  2) El aporte base de la regla adaptativa sin predicción (Sin ML vs. Tiempo Fijo)
  3) El beneficio adicional puro atribuible al Machine Learning (Mejor ML vs. Sin ML)
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats


ORDEN_ESCENARIOS = [
    "Demanda_Baja",
    "Base_Jueves",
    "Demanda_Alta",
    "Estres_Tunel",
    "Estres_Buses",
    "Estres_Evento_SanBorja",
]

NOMBRES_ESCENARIOS = {
    "Demanda_Baja":           "1. Demanda Baja (día fluido)",
    "Base_Jueves":            "2. Día Hábil Base (Jueves)",
    "Demanda_Alta":           "3. Demanda Alta (día pesado)",
    "Estres_Tunel":           "4. Desvío del Túnel (atípico)",
    "Estres_Buses":           "5. Sobrecarga de Buses (atípico)",
    "Estres_Evento_SanBorja": "6. Evento Masivo San Borja (atípico)",
}

ETIQUETAS_CORTAS_ESC = {
    "Demanda_Baja":           "Demanda Baja\n(Día fluido)",
    "Base_Jueves":            "Día Hábil Base\n(Jueves)",
    "Demanda_Alta":           "Demanda Alta\n(Día pesado)",
    "Estres_Tunel":           "Desvío Túnel\n(Atípico)",
    "Estres_Buses":           "Sobrecarga Buses\n(Atípico)",
    "Estres_Evento_SanBorja": "Evento Masivo\n(Atípico)",
}

NOMBRES_PROTOCOLOS = {
    "fijo":   "Tiempo Fijo (42/42 s)",
    "sin_ml": "Adaptativo sin ML",
    "ml_hgb": "Adaptativo + LightGBM",
    "ml_rf":  "Adaptativo + Random Forest",
    "ml_svr": "Adaptativo + SVR (RBF)",
}

# Composición anual realista (365 días = 315 días cotidianos + 50 días con contingencias atípicas)
DIAS_ANIO_ESCENARIO = {
    "Base_Jueves":            180,
    "Demanda_Alta":           80,
    "Demanda_Baja":           55,
    "Estres_Tunel":           17,
    "Estres_Buses":           17,
    "Estres_Evento_SanBorja": 16,
}

# Parámetros conservadores para valorización en Lima Metropolitana
OCUPACION_PROM_PERS_VEH = 1.50    # personas/vehículo (conservador considerando autos + buses)
VALOR_HORA_PERSONA_SOLES = 10.00  # S/ por hora-persona ahorrada (referencia prudente MTC/MEF)
PRECIO_COMBUSTIBLE_SOLES_L = 4.50 # S/ por litro (~S/ 17.00 / galón en Lima)


def _pruebas_pareadas(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Calcula t-test pareado y Wilcoxon para (a - b), donde positivo indica que b mejora a."""
    diff = a - b
    if len(diff) >= 2 and np.std(diff, ddof=1) > 1e-9:
        t_stat, p_t = stats.ttest_rel(a, b)
        try:
            _, p_w = stats.wilcoxon(a, b)
        except ValueError:
            p_w = float(p_t)
        return float(t_stat), float(p_t), float(p_w)
    return float("nan"), 1.0, 1.0


def seleccionar_ganador_ml(df_eval: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    """
    Evalúa los 3 modelos ML (ml_hgb, ml_rf, ml_svr) frente a fijo y sin_ml usando el promedio
    ponderado anual (365 días) de espera, demora y CO2, retornando el código del modelo ganador
    y la tabla resumen global por protocolo.
    """
    prots = [p for p in ["fijo", "sin_ml", "ml_hgb", "ml_rf", "ml_svr"] if p in df_eval["protocolo"].unique()]
    filas = []
    for prot in prots:
        sub = df_eval[df_eval["protocolo"] == prot]
        med = sub.groupby("escenario")[["espera_media_s", "demora_media_s", "espera_p95_s", "espera_total_horas", "co2_kg", "combustible_L", "vehiculos"]].mean()

        pesos = pd.Series(DIAS_ANIO_ESCENARIO).reindex(med.index)
        w_pond = float((med["espera_media_s"] * pesos).sum() / pesos.sum())
        d_pond = float((med["demora_media_s"] * pesos).sum() / pesos.sum())
        w_norm = float(med.loc[["Demanda_Baja", "Base_Jueves", "Demanda_Alta"], "espera_media_s"].mean())
        w_estr = float(med.loc[["Estres_Tunel", "Estres_Buses", "Estres_Evento_SanBorja"], "espera_media_s"].mean())
        hrs_anual = float((med["espera_total_horas"] * pesos).sum())
        co2_anual_t = float((med["co2_kg"] * pesos).sum() / 1000.0)
        comb_anual_L = float((med["combustible_L"] * pesos).sum())

        filas.append({
            "protocolo": prot,
            "Protocolo": NOMBRES_PROTOCOLOS[prot],
            "Espera pond. anual (s)": round(w_pond, 2),
            "Espera cotidianos (s)": round(w_norm, 2),
            "Espera atípicos (s)": round(w_estr, 2),
            "Demora pond. anual (s)": round(d_pond, 2),
            "Espera anual (h-veh)": round(hrs_anual, 0),
            "CO2 anual (t)": round(co2_anual_t, 1),
            "Combustible anual (L)": round(comb_anual_L, 0),
        })

    df_glob = pd.DataFrame(filas)
    fijo_w = float(df_glob.loc[df_glob["protocolo"] == "fijo", "Espera pond. anual (s)"].iloc[0])
    df_glob["Reducción vs. Fijo (%)"] = ((fijo_w - df_glob["Espera pond. anual (s)"]) / fijo_w * 100.0).round(2)

    df_ml = df_glob[df_glob["protocolo"].str.startswith("ml_")].sort_values("Espera pond. anual (s)")
    ganador = str(df_ml.iloc[0]["protocolo"])
    return ganador, df_glob


def construir_analisis_completo(
    df_eval: pd.DataFrame,
    prot_ganador: str | None = None,
) -> tuple[str, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Retorna:
      1) prot_ganador: código del mejor modelo ML en SUMO ('ml_hgb', 'ml_rf' o 'ml_svr')
      2) df_glob: resumen ponderado anual de los 5 protocolos
      3) df_est: tabla estadística pareada por escenario (Fijo vs. Sin ML vs. Top 3 + pruebas)
      4) df_imp_diario: impacto ambiental y económico diario (13.5 h) por escenario
      5) df_descomposicion_anual: proyección anual (365 días) separando Regla Adaptativa vs. Aporte puro ML
    """
    gan_auto, df_glob = seleccionar_ganador_ml(df_eval)
    prot_g = prot_ganador or gan_auto

    filas_est = []
    filas_imp = []

    for esc in ORDEN_ESCENARIOS:
        sub = df_eval[df_eval["escenario"] == esc]
        if sub.empty:
            continue

        piv_w = sub.pivot(index="semilla", columns="protocolo", values="espera_media_s").sort_index()
        piv_d = sub.pivot(index="semilla", columns="protocolo", values="demora_media_s").sort_index()
        piv_p95 = sub.pivot(index="semilla", columns="protocolo", values="espera_p95_s").sort_index()
        piv_h = sub.pivot(index="semilla", columns="protocolo", values="espera_total_horas").sort_index()
        piv_co2 = sub.pivot(index="semilla", columns="protocolo", values="co2_kg").sort_index()
        piv_fuel = sub.pivot(index="semilla", columns="protocolo", values="combustible_L").sort_index()
        piv_veh = sub.pivot(index="semilla", columns="protocolo", values="vehiculos").sort_index()

        n_sem = len(piv_w)
        w_f = piv_w["fijo"].values
        w_s = piv_w["sin_ml"].values
        w_g = piv_w[prot_g].values

        t_gf, p_t_gf, p_w_gf = _pruebas_pareadas(w_f, w_g)
        t_gs, p_t_gs, p_w_gs = _pruebas_pareadas(w_s, w_g)

        red_total_pct = (w_f.mean() - w_g.mean()) / w_f.mean() * 100.0
        red_sinml_pct = (w_f.mean() - w_s.mean()) / w_f.mean() * 100.0
        red_ml_vs_sinml_pct = (w_s.mean() - w_g.mean()) / w_s.mean() * 100.0
        red_dem_pct = (piv_d["fijo"].mean() - piv_d[prot_g].mean()) / piv_d["fijo"].mean() * 100.0

        mejor_esc_ml = min(["ml_hgb", "ml_rf", "ml_svr"], key=lambda p: piv_w[p].mean())

        filas_est.append({
            "escenario_cod": esc,
            "Escenario": NOMBRES_ESCENARIOS[esc],
            "n_semillas": n_sem,
            "Fijo (s)": round(float(w_f.mean()), 2),
            "DE Fijo": round(float(w_f.std(ddof=1)), 2) if n_sem > 1 else 0.0,
            "Sin ML (s)": round(float(w_s.mean()), 2),
            "LightGBM (s)": round(float(piv_w["ml_hgb"].mean()), 2),
            "Random Forest (s)": round(float(piv_w["ml_rf"].mean()), 2),
            "SVR (s)": round(float(piv_w["ml_svr"].mean()), 2),
            "Ganador ML (s)": round(float(w_g.mean()), 2),
            "DE Ganador": round(float(w_g.std(ddof=1)), 2) if n_sem > 1 else 0.0,
            "Mejor ML esc.": NOMBRES_PROTOCOLOS[mejor_esc_ml].replace("Adaptativo + ", ""),
            "Red. vs Fijo (%)": round(float(red_total_pct), 1),
            "Red. SinML vs Fijo (%)": round(float(red_sinml_pct), 1),
            "Extra ML vs SinML (%)": round(float(red_ml_vs_sinml_pct), 2),
            "Red. Demora (%)": round(float(red_dem_pct), 1),
            "P95 Fijo (s)": round(float(piv_p95["fijo"].mean()), 1),
            "P95 Ganador (s)": round(float(piv_p95[prot_g].mean()), 1),
            "p_ttest_vs_fijo": float(p_t_gf),
            "p_wilc_vs_fijo": float(p_w_gf),
            "p_ttest_vs_sinml": float(p_t_gs),
            "victorias_vs_fijo": int((w_f > w_g).sum()),
            "victorias_vs_sinml": int((w_s > w_g).sum()),
        })

        # Impacto diario (13.5 h) — Total (Ganador ML vs Fijo) y Puro ML (Ganador ML vs Sin ML)
        hrs_veh_tot = float((piv_h["fijo"] - piv_h[prot_g]).mean())
        hrs_veh_ml = float((piv_h["sin_ml"] - piv_h[prot_g]).mean())
        hrs_pers_tot = hrs_veh_tot * OCUPACION_PROM_PERS_VEH
        hrs_pers_ml = hrs_veh_ml * OCUPACION_PROM_PERS_VEH

        co2_tot = float((piv_co2["fijo"] - piv_co2[prot_g]).mean())
        co2_ml = float((piv_co2["sin_ml"] - piv_co2[prot_g]).mean())
        co2_pct = float(co2_tot / piv_co2["fijo"].mean() * 100.0)

        comb_tot = float((piv_fuel["fijo"] - piv_fuel[prot_g]).mean())
        comb_ml = float((piv_fuel["sin_ml"] - piv_fuel[prot_g]).mean())

        s_tiempo_tot = hrs_pers_tot * VALOR_HORA_PERSONA_SOLES
        s_comb_tot = comb_tot * PRECIO_COMBUSTIBLE_SOLES_L
        s_tot = s_tiempo_tot + s_comb_tot

        s_tiempo_ml = hrs_pers_ml * VALOR_HORA_PERSONA_SOLES
        s_comb_ml = comb_ml * PRECIO_COMBUSTIBLE_SOLES_L
        s_ml = s_tiempo_ml + s_comb_ml

        filas_imp.append({
            "escenario_cod": esc,
            "Escenario": NOMBRES_ESCENARIOS[esc],
            "Dias_anio": DIAS_ANIO_ESCENARIO[esc],
            "Vehiculos_dia": int(round(float(piv_veh["fijo"].mean()))),
            "Horas_pers_dia_tot": round(hrs_pers_tot, 1),
            "Horas_pers_dia_ml": round(hrs_pers_ml, 1),
            "CO2_kg_dia_tot": round(co2_tot, 1),
            "CO2_kg_dia_ml": round(co2_ml, 1),
            "Red_CO2_pct": round(co2_pct, 2),
            "Comb_L_dia_tot": round(comb_tot, 1),
            "Comb_L_dia_ml": round(comb_ml, 1),
            "Soles_tiempo_dia_tot": round(s_tiempo_tot, 1),
            "Soles_comb_dia_tot": round(s_comb_tot, 1),
            "Soles_dia_tot": round(s_tot, 1),
            "Soles_dia_ml": round(s_ml, 1),
        })

    df_est = pd.DataFrame(filas_est)
    df_imp = pd.DataFrame(filas_imp)

    # Descomposición anual (365 días ponderados): Total vs. Regla Adaptativa sola vs. Aporte puro ML
    dias = df_imp["Dias_anio"]
    hrs_tot_an = float((df_imp["Horas_pers_dia_tot"] * dias).sum())
    hrs_ml_an = float((df_imp["Horas_pers_dia_ml"] * dias).sum())
    hrs_regla_an = hrs_tot_an - hrs_ml_an

    co2_tot_an = float((df_imp["CO2_kg_dia_tot"] * dias).sum() / 1000.0)
    co2_ml_an = float((df_imp["CO2_kg_dia_ml"] * dias).sum() / 1000.0)
    co2_regla_an = co2_tot_an - co2_ml_an

    comb_tot_an = float((df_imp["Comb_L_dia_tot"] * dias).sum())
    comb_ml_an = float((df_imp["Comb_L_dia_ml"] * dias).sum())
    comb_regla_an = comb_tot_an - comb_ml_an

    sol_tot_an = float((df_imp["Soles_dia_tot"] * dias).sum())
    sol_ml_an = float((df_imp["Soles_dia_ml"] * dias).sum())
    sol_regla_an = sol_tot_an - sol_ml_an

    df_desc = pd.DataFrame([
        {
            "Componente": "1. Regla adaptativa sola (Sin ML vs. Fijo)",
            "Horas-persona / año": round(hrs_regla_an, 0),
            "CO2 evitado (t / año)": round(co2_regla_an, 1),
            "Combustible (L / año)": round(comb_regla_an, 0),
            "Beneficio económico (S/ / año)": round(sol_regla_an, 0),
            "Participación (%)": round(sol_regla_an / sol_tot_an * 100.0, 1) if sol_tot_an else 0.0,
        },
        {
            "Componente": f"2. Aporte adicional puro del ML ({NOMBRES_PROTOCOLOS[prot_g]} vs. Sin ML)",
            "Horas-persona / año": round(hrs_ml_an, 0),
            "CO2 evitado (t / año)": round(co2_ml_an, 1),
            "Combustible (L / año)": round(comb_ml_an, 0),
            "Beneficio económico (S/ / año)": round(sol_ml_an, 0),
            "Participación (%)": round(sol_ml_an / sol_tot_an * 100.0, 1) if sol_tot_an else 0.0,
        },
        {
            "Componente": f"TOTAL SISTEMA ({NOMBRES_PROTOCOLOS[prot_g]} vs. Tiempo Fijo)",
            "Horas-persona / año": round(hrs_tot_an, 0),
            "CO2 evitado (t / año)": round(co2_tot_an, 1),
            "Combustible (L / año)": round(comb_tot_an, 0),
            "Beneficio económico (S/ / año)": round(sol_tot_an, 0),
            "Participación (%)": 100.0,
        },
    ])

    return prot_g, df_glob, df_est, df_imp, df_desc


if __name__ == "__main__":
    raiz = Path(__file__).resolve().parents[1]
    csv_ev = raiz / "data" / "evaluacion_pareada_15min.csv"
    df_ev = pd.read_csv(csv_ev)
    prot_g, df_glob, df_est, df_imp, df_desc = construir_analisis_completo(df_ev)
    df_est.to_csv(raiz / "data" / "resumen_estadistico_15min.csv", index=False, encoding="utf-8")
    df_imp.to_csv(raiz / "data" / "resumen_impacto_15min.csv", index=False, encoding="utf-8")
    df_desc.to_csv(raiz / "data" / "descomposicion_anual_15min.csv", index=False, encoding="utf-8")
    print(f"Ganador ML en SUMO: {prot_g} ({NOMBRES_PROTOCOLOS[prot_g]})")
    print("\n=== RESUMEN PONDERADO ANUAL ===")
    print(df_glob.to_string(index=False))
    print("\n=== COMPARATIVA POR ESCENARIO ===")
    print(df_est[["Escenario", "Fijo (s)", "Sin ML (s)", "LightGBM (s)", "Random Forest (s)", "SVR (s)", "Red. vs Fijo (%)", "Extra ML vs SinML (%)"]].to_string(index=False))
    print("\n=== DESCOMPOSICIÓN ANUAL (365 DÍAS) ===")
    print(df_desc.to_string(index=False))
