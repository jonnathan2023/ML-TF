"""
Análisis Estadístico Pareado e Impacto Ambiental y Económico (S/)
para la comparación Tiempo Fijo vs. Semáforo Adaptativo ML (SVR).

Utiliza los resultados de las 10 semillas aleatorias pareadas por escenario guardados en
`data/evaluacion_pareada_semaforo.csv` y aplica pruebas pareadas (t-test y Wilcoxon) más
una valorización económica conservadora para Lima Metropolitana.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats


NOMBRES_CASOS = {
    ("Demanda_Baja", "mediodia"):    "1. Demanda Baja (Mediodía fluido)",
    ("Estres_Tunel", "manana"):      "2. Desvío del Túnel JP (Estrés asimétrico)",
    ("Base_Jueves",  "tarde_noche"): "3. Día Hábil Base (Tarde–Noche, La Rambla)",
    ("Estres_Buses", "manana"):      "4. Sobrecarga de Buses (Estación La Cultura)",
    ("Base_Jueves",  "manana"):      "5. Día Hábil Base (Mañana, hora punta)",
    ("Demanda_Alta", "manana"):      "6. Demanda Alta (Saturación generalizada)",
}

# Parámetros conservadores para valorización en Lima Metropolitana (transparentes y defendibles)
OCUPACION_PROM_PERS_VEH = 1.50   # personas/vehículo (conservador considerando autos + buses)
VALOR_HORA_PERSONA_SOLES = 10.00 # S/ por hora-persona ahorrada (referencia conservadora MTC/MEF)
PRECIO_COMBUSTIBLE_SOLES_L = 4.50 # S/ por litro (~S/ 17.00 / galón en Lima)


def _etiqueta_p(p: float) -> str:
    if p < 0.001:
        return "p < 0.001 (Sí)"
    if p < 0.05:
        return f"p = {p:.3f} (Sí)"
    return f"p = {p:.3f} (No)"


def construir_resumen_pareado(df_eval: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Construye:
      1) df_estad: tabla estadística pareada (Tiempo Fijo vs. Adaptativo SVR + t-test y Wilcoxon).
      2) df_impacto: tabla de impacto ambiental (CO2, combustible) y económico (S/) por franja de 3 h.
    """
    filas_est = []
    filas_imp = []

    orden_claves = list(NOMBRES_CASOS.keys())
    for esc, per in orden_claves:
        sub = df_eval[(df_eval["escenario"] == esc) & (df_eval["periodo"] == per)]
        if sub.empty:
            continue

        fijo = sub[sub["modo_control"] == "fijo"].sort_values("semilla").reset_index(drop=True)
        adap = sub[sub["modo_control"] == "adaptativo_ml"].sort_values("semilla").reset_index(drop=True)
        assert (fijo["semilla"].values == adap["semilla"].values).all(), "Semillas desalineadas"

        n_sem = len(fijo)
        w_f, w_a = fijo["espera_media_s"].values, adap["espera_media_s"].values
        l_f, l_a = fijo["demora_media_s"].values, adap["demora_media_s"].values
        p95_f, p95_a = fijo["espera_p95_s"].values, adap["espera_p95_s"].values
        co2_f, co2_a = fijo["co2_kg"].values, adap["co2_kg"].values
        comb_f, comb_a = fijo["combustible_L"].values, adap["combustible_L"].values
        hrs_f, hrs_a = fijo["espera_total_horas"].values, adap["espera_total_horas"].values

        diff_w = w_f - w_a  # positivo = mejora (menor espera)
        mej_w_pct = float((w_f.mean() - w_a.mean()) / w_f.mean() * 100.0)
        mej_l_pct = float((l_f.mean() - l_a.mean()) / l_f.mean() * 100.0)
        mej_co2_pct = float((co2_f.mean() - co2_a.mean()) / co2_f.mean() * 100.0)

        if n_sem >= 2 and np.std(diff_w, ddof=1) > 1e-9:
            t_stat, p_t = stats.ttest_rel(w_f, w_a)
            try:
                _, p_wilc = stats.wilcoxon(w_f, w_a)
            except ValueError:
                p_wilc = float(p_t)
        else:
            t_stat, p_t, p_wilc = np.nan, 1.0, 1.0

        etiqueta = NOMBRES_CASOS[(esc, per)]
        filas_est.append({
            "escenario_cod": esc,
            "periodo_cod": per,
            "Escenario": etiqueta,
            "n_semillas": n_sem,
            "Espera Fijo (s)": round(float(w_f.mean()), 2),
            "DE Fijo (s)": round(float(w_f.std(ddof=1)), 2) if n_sem > 1 else 0.0,
            "Espera SVR (s)": round(float(w_a.mean()), 2),
            "DE SVR (s)": round(float(w_a.std(ddof=1)), 2) if n_sem > 1 else 0.0,
            "Reducción Espera (%)": round(mej_w_pct, 1),
            "Reducción Demora (%)": round(mej_l_pct, 1),
            "Espera P95 Fijo (s)": round(float(p95_f.mean()), 1),
            "Espera P95 SVR (s)": round(float(p95_a.mean()), 1),
            "t_pareado": round(float(t_stat), 2) if not np.isnan(t_stat) else np.nan,
            "p_ttest": float(p_t),
            "p_wilcoxon": float(p_wilc),
            "Significativo (α=0.05)": _etiqueta_p(float(p_t)),
        })

        # Impacto ambiental y económico promedio por franja de 3 horas
        hrs_veh_ahorr = float((hrs_f - hrs_a).mean())
        hrs_pers_ahorr = hrs_veh_ahorr * OCUPACION_PROM_PERS_VEH
        co2_evitado_kg = float((co2_f - co2_a).mean())
        comb_ahorrado_L = float((comb_f - comb_a).mean())

        ahorro_tiempo_s = hrs_pers_ahorr * VALOR_HORA_PERSONA_SOLES
        ahorro_comb_s = comb_ahorrado_L * PRECIO_COMBUSTIBLE_SOLES_L
        ahorro_total_s = ahorro_tiempo_s + ahorro_comb_s

        filas_imp.append({
            "escenario_cod": esc,
            "periodo_cod": per,
            "Escenario": etiqueta,
            "Vehículos prom. (3 h)": int(round(float(fijo["vehiculos"].mean()))),
            "Horas-persona ahorradas (3 h)": round(hrs_pers_ahorr, 1),
            "CO2 evitado (kg / 3 h)": round(co2_evitado_kg, 1),
            "Reducción CO2 (%)": round(mej_co2_pct, 1),
            "Combustible ahorrado (L / 3 h)": round(comb_ahorrado_L, 1),
            "Ahorro tiempo (S/ / 3 h)": round(ahorro_tiempo_s, 1),
            "Ahorro comb. (S/ / 3 h)": round(ahorro_comb_s, 1),
            "Beneficio total (S/ / 3 h)": round(ahorro_total_s, 1),
        })

    return pd.DataFrame(filas_est), pd.DataFrame(filas_imp)


if __name__ == "__main__":
    raiz = Path(__file__).resolve().parents[1]
    df_ev = pd.read_csv(raiz / "data" / "evaluacion_pareada_semaforo.csv")
    df_est, df_imp = construir_resumen_pareado(df_ev)
    df_est.to_csv(raiz / "data" / "resumen_estadistico_pareado.csv", index=False, encoding="utf-8")
    df_imp.to_csv(raiz / "data" / "resumen_impacto_economico.csv", index=False, encoding="utf-8")
    print("=== RESUMEN ESTADÍSTICO PAREADO ===")
    print(df_est[["Escenario", "Espera Fijo (s)", "Espera SVR (s)", "Reducción Espera (%)", "Significativo (α=0.05)"]].to_string(index=False))
    print("\n=== RESUMEN IMPACTO AMBIENTAL Y ECONÓMICO (por franja de 3 h) ===")
    print(df_imp[["Escenario", "Horas-persona ahorradas (3 h)", "CO2 evitado (kg / 3 h)", "Reducción CO2 (%)", "Beneficio total (S/ / 3 h)"]].to_string(index=False))
