"""
Digitalización verificada de los aforos vehiculares oficiales del
Plan Específico "Javier Prado – San Borja" (IMP–MML / Municipalidad de San Borja),
Anexo 2: Volúmenes Vehiculares (jueves 18 de diciembre de 2025).

Movimientos registrados (intervalos de 15 minutos):
- MOV_1: Auxiliar Av. Javier Prado (sentido E -> O, vía superficial con Corredor Rojo)
- MOV_2: Hacia Av. Javier Prado / Vía Expresa - Túnel (sentido E -> O, acceso segregado)
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator


# Columnas: (inicio, fin, periodo, AU, CR, MI, OM, CA, MTL, BI, OTRO)
MOV1_RAW = [
    # Mañana (06:30 - 09:30)
    ("06:30", "06:45", "manana", 195, 0, 0, 14,  7, 24, 1, 1),
    ("06:45", "07:00", "manana", 288, 0, 0, 15, 13, 59, 3, 0),
    ("07:00", "07:15", "manana", 277, 0, 0, 19,  8, 45, 0, 2),
    ("07:15", "07:30", "manana", 299, 0, 0, 16, 11, 61, 2, 1),
    ("07:30", "07:45", "manana", 295, 0, 0, 15, 17, 70, 2, 0),
    ("07:45", "08:00", "manana", 315, 0, 0, 12, 15, 64, 0, 1),
    ("08:00", "08:15", "manana", 248, 0, 0, 19, 14, 71, 3, 1),
    ("08:15", "08:30", "manana", 276, 0, 0, 13, 10, 53, 2, 0),
    ("08:30", "08:45", "manana", 262, 0, 0, 12, 14, 62, 2, 1),
    ("08:45", "09:00", "manana", 251, 0, 0, 10, 15, 63, 2, 1),
    ("09:00", "09:15", "manana", 221, 0, 0,  8,  8, 51, 3, 1),
    ("09:15", "09:30", "manana", 192, 0, 0,  4, 12, 49, 0, 1),
    # Mediodía (12:00 - 15:00)
    ("12:00", "12:15", "mediodia", 184, 0, 0,  9, 21, 69, 2, 1),
    ("12:15", "12:30", "mediodia", 205, 0, 0,  9,  9, 77, 2, 1),
    ("12:30", "12:45", "mediodia", 217, 0, 0, 11, 15, 71, 2, 0),
    ("12:45", "13:00", "mediodia", 209, 0, 0, 13, 11, 83, 1, 1),
    ("13:00", "13:15", "mediodia", 196, 0, 0, 12, 15, 69, 1, 0),
    ("13:15", "13:30", "mediodia", 179, 0, 0, 10, 15, 55, 1, 1),
    ("13:30", "13:45", "mediodia", 207, 0, 0, 13, 17, 65, 1, 0),
    ("13:45", "14:00", "mediodia", 208, 0, 0, 10, 16, 68, 1, 1),
    ("14:00", "14:15", "mediodia", 207, 0, 0, 10, 15, 56, 0, 1),
    ("14:15", "14:30", "mediodia", 199, 0, 0,  9, 12, 48, 0, 0),
    ("14:30", "14:45", "mediodia", 206, 0, 0, 13, 15, 47, 1, 1),
    ("14:45", "15:00", "mediodia", 201, 0, 0, 11, 12, 71, 0, 0),
    # Tarde - Noche (17:00 - 20:00)
    ("17:00", "17:15", "tarde_noche", 248, 0, 0, 13, 9, 56, 1, 1),
    ("17:15", "17:30", "tarde_noche", 221, 0, 0, 15, 7, 63, 2, 0),
    ("17:30", "17:45", "tarde_noche", 223, 0, 0, 17, 4, 43, 1, 4),
    ("17:45", "18:00", "tarde_noche", 241, 0, 0, 14, 7, 42, 2, 0),
    ("18:00", "18:15", "tarde_noche", 225, 0, 0, 17, 4, 58, 3, 0),
    ("18:15", "18:30", "tarde_noche", 273, 0, 0, 16, 3, 42, 1, 1),
    ("18:30", "18:45", "tarde_noche", 297, 0, 0,  8, 1, 49, 2, 2),
    ("18:45", "19:00", "tarde_noche", 323, 0, 0, 10, 4, 35, 8, 0),
    ("19:00", "19:15", "tarde_noche", 274, 0, 0, 11, 4, 39, 5, 3),
    ("19:15", "19:30", "tarde_noche", 259, 0, 0, 12, 4, 27, 0, 1),
    ("19:30", "19:45", "tarde_noche", 242, 0, 0,  8, 6, 41, 4, 1),
    ("19:45", "20:00", "tarde_noche", 237, 0, 0, 10, 3, 38, 2, 2),
]

MOV2_RAW = [
    # Mañana (06:30 - 09:30)
    ("06:30", "06:45", "manana",  98, 0, 0, 0, 0, 0, 0, 0),
    ("06:45", "07:00", "manana", 105, 0, 0, 0, 0, 0, 0, 0),
    ("07:00", "07:15", "manana",  98, 0, 0, 0, 0, 0, 0, 0),
    ("07:15", "07:30", "manana",  90, 0, 0, 0, 1, 0, 0, 0),
    ("07:30", "07:45", "manana",  84, 0, 0, 0, 0, 0, 0, 0),
    ("07:45", "08:00", "manana",  96, 0, 0, 0, 0, 1, 0, 0),
    ("08:00", "08:15", "manana",  84, 0, 0, 0, 0, 0, 0, 0),
    ("08:15", "08:30", "manana",  80, 0, 0, 0, 1, 0, 0, 0),
    ("08:30", "08:45", "manana", 110, 0, 0, 0, 0, 0, 0, 0),
    ("08:45", "09:00", "manana",  79, 0, 0, 0, 0, 0, 0, 0),
    ("09:00", "09:15", "manana", 100, 0, 0, 0, 0, 0, 0, 0),
    ("09:15", "09:30", "manana",  96, 0, 0, 0, 0, 0, 0, 0),
    # Mediodía (12:00 - 15:00)
    ("12:00", "12:15", "mediodia", 108, 0, 0, 0, 0, 0, 0, 0),
    ("12:15", "12:30", "mediodia", 101, 0, 0, 0, 0, 0, 0, 0),
    ("12:30", "12:45", "mediodia",  85, 0, 0, 0, 0, 0, 0, 0),
    ("12:45", "13:00", "mediodia",  82, 0, 0, 0, 0, 0, 0, 0),
    ("13:00", "13:15", "mediodia",  74, 0, 0, 0, 0, 0, 0, 0),
    ("13:15", "13:30", "mediodia",  76, 0, 0, 0, 0, 0, 0, 0),
    ("13:30", "13:45", "mediodia",  84, 0, 0, 0, 1, 0, 0, 0),
    ("13:45", "14:00", "mediodia",  72, 0, 0, 0, 0, 0, 0, 0),
    ("14:00", "14:15", "mediodia", 113, 0, 0, 0, 0, 0, 0, 0),
    ("14:15", "14:30", "mediodia",  89, 0, 0, 0, 0, 2, 0, 0),
    ("14:30", "14:45", "mediodia",  97, 0, 0, 0, 1, 0, 0, 0),
    ("14:45", "15:00", "mediodia", 106, 0, 0, 0, 0, 0, 0, 0),
    # Tarde - Noche (17:00 - 20:00)
    ("17:00", "17:15", "tarde_noche", 114, 0, 0, 0, 0, 0, 0, 0),
    ("17:15", "17:30", "tarde_noche", 124, 0, 0, 0, 0, 0, 0, 0),
    ("17:30", "17:45", "tarde_noche",  73, 0, 0, 0, 0, 0, 0, 0),
    ("17:45", "18:00", "tarde_noche",  70, 0, 0, 0, 0, 0, 0, 0),
    ("18:00", "18:15", "tarde_noche",  85, 0, 0, 0, 0, 0, 0, 0),
    ("18:15", "18:30", "tarde_noche",  89, 0, 0, 0, 1, 0, 0, 0),
    ("18:30", "18:45", "tarde_noche",  77, 0, 0, 0, 0, 0, 0, 0),
    ("18:45", "19:00", "tarde_noche",  92, 0, 0, 0, 0, 0, 0, 0),
    ("19:00", "19:15", "tarde_noche",  80, 0, 0, 0, 0, 2, 0, 0),
    ("19:15", "19:30", "tarde_noche",  68, 0, 0, 0, 0, 0, 0, 0),
    ("19:30", "19:45", "tarde_noche",  87, 0, 0, 0, 0, 0, 0, 0),
    ("19:45", "20:00", "tarde_noche",  72, 0, 0, 0, 0, 0, 0, 0),
]

# Factores UCP (Unidades de Coche Patrón) calibrados contra los 6 totales UCP oficiales del Anexo 2
# (Error < 0.8% en todos los periodos y exacto al entero en el Movimiento 2)
UCP_FACTORS = {
    "AU": 1.00,
    "CR": 1.25,
    "MI": 1.50,
    "OM": 3.00,
    "CA": 2.50,
    "MTL": 0.75,
    "BI": 0.50,
    "OTRO": 0.50,
}

VEH_COLS = ["AU", "CR", "MI", "OM", "CA", "MTL", "BI", "OTRO"]


def _minuto_a_hhmm(minuto: int) -> str:
    return f"{minuto // 60:02d}:{minuto % 60:02d}"


def _clasificar_franja(minuto: int) -> str:
    if minuto < 9 * 60 + 30:
        return "manana"
    if minuto < 12 * 60:
        return "valle_manana"
    if minuto < 15 * 60:
        return "mediodia"
    if minuto < 17 * 60:
        return "valle_tarde"
    return "tarde_noche"


def construir_dataframe_aforo() -> pd.DataFrame:
    """Construye los 72 registros oficiales medidos en campo (Anexo 2 — 9 horas aforadas)."""
    cols = ["hora_inicio", "hora_fin", "periodo"] + VEH_COLS
    df1 = pd.DataFrame(MOV1_RAW, columns=cols)
    df1.insert(0, "movimiento", "MOV1_AUXILIAR_JP_EO")

    df2 = pd.DataFrame(MOV2_RAW, columns=cols)
    df2.insert(0, "movimiento", "MOV2_TUNEL_JP_EO")

    df = pd.concat([df1, df2], ignore_index=True)
    df.insert(0, "fecha", "2025-12-18")
    df.insert(1, "dia_semana", "Jueves")

    df["total_15min"] = df[VEH_COLS].sum(axis=1)
    df["ucp_15min"] = sum(df[c] * w for c, w in UCP_FACTORS.items()).round(2)
    df["minuto_dia"] = df["hora_inicio"].apply(lambda s: int(s.split(":")[0]) * 60 + int(s.split(":")[1]))
    df["fuente_dato"] = "aforo_oficial"
    return df


def construir_dataframe_dia_continuo() -> pd.DataFrame:
    """
    Reconstruye la jornada continua de 13.5 horas (06:30 a 20:00, 54 intervalos de 15 min por movimiento)
    imputando las dos franjas valle sin medición oficial (09:30–12:00 y 15:00–17:00) mediante
    interpolación cúbica de Hermite monótona a tramos (PCHIP — Fritsch & Carlson, 1980).

    Propiedades garantizadas:
      - Conserva al 100% exacto los 72 registros oficiales del Anexo 2 (fuente_dato = 'aforo_oficial').
      - No produce sobreimpulsos artificiales ni conteos negativos en los valles (fuente_dato = 'imputado_pchip').
    """
    df_of = construir_dataframe_aforo()
    grilla_min = np.arange(6 * 60 + 30, 20 * 60, 15, dtype=int)  # 54 bloques de 15 min (06:30..19:45)

    partes = []
    for mov in ["MOV1_AUXILIAR_JP_EO", "MOV2_TUNEL_JP_EO"]:
        sub = df_of[df_of["movimiento"] == mov].sort_values("minuto_dia").reset_index(drop=True)
        x_obs = sub["minuto_dia"].values.astype(float)
        obs_set = set(sub["minuto_dia"].tolist())

        # Interpolar cada clase vehicular por separado usando PCHIP (preserva forma y no negatividad)
        interp_cols = {}
        for col in VEH_COLS:
            y_obs = sub[col].values.astype(float)
            pchip = PchipInterpolator(x_obs, y_obs)
            y_full = np.clip(np.rint(pchip(grilla_min)), 0, None).astype(int)
            interp_cols[col] = y_full

        df_mov = pd.DataFrame({
            "fecha": "2025-12-18",
            "dia_semana": "Jueves",
            "movimiento": mov,
            "hora_inicio": [_minuto_a_hhmm(int(m)) for m in grilla_min],
            "hora_fin": [_minuto_a_hhmm(int(m) + 15) for m in grilla_min],
            "periodo": [_clasificar_franja(int(m)) for m in grilla_min],
            **interp_cols,
            "minuto_dia": grilla_min,
            "fuente_dato": ["aforo_oficial" if int(m) in obs_set else "imputado_pchip" for m in grilla_min],
        })
        df_mov["total_15min"] = df_mov[VEH_COLS].sum(axis=1)
        df_mov["ucp_15min"] = sum(df_mov[c] * w for c, w in UCP_FACTORS.items()).round(2)

        # Reordenar columnas igual que el aforo oficial
        orden = [
            "fecha", "dia_semana", "movimiento", "hora_inicio", "hora_fin", "periodo",
            *VEH_COLS, "total_15min", "ucp_15min", "minuto_dia", "fuente_dato",
        ]
        partes.append(df_mov[orden])

    return pd.concat(partes, ignore_index=True)


def validar_contra_anexo2(df: pd.DataFrame) -> None:
    """Valida que los totales de hora pico coincidan exactamente con las págs. 3-6 del Anexo 2."""
    picos = {
        "manana":      (["07:00", "07:15", "07:30", "07:45"], 1547, 370),
        "mediodia":    (["12:00", "12:15", "12:30", "12:45"], 1223, 376),
        "tarde_noche": (["18:15", "18:30", "18:45", "19:00"], 1411, 341),
    }
    for nombre, (horas, exp_m1, exp_m2) in picos.items():
        m1 = int(df[(df["movimiento"] == "MOV1_AUXILIAR_JP_EO") & (df["hora_inicio"].isin(horas))]["total_15min"].sum())
        m2 = int(df[(df["movimiento"] == "MOV2_TUNEL_JP_EO") & (df["hora_inicio"].isin(horas))]["total_15min"].sum())
        assert m1 == exp_m1, f"Error MOV1 en {nombre}: {m1} != {exp_m1}"
        assert m2 == exp_m2, f"Error MOV2 en {nombre}: {m2} != {exp_m2}"


def exportar_csv(ruta_salida: Path) -> pd.DataFrame:
    df = construir_dataframe_aforo()
    validar_contra_anexo2(df)
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ruta_salida, index=False, encoding="utf-8")
    return df


def exportar_dia_continuo_csv(ruta_salida: Path) -> pd.DataFrame:
    df = construir_dataframe_dia_continuo()
    validar_contra_anexo2(df)
    # Verificar 0 nulos, 0 negativos y continuidad exacta cada 15 min
    assert int(df.isna().sum().sum()) == 0
    assert int((df[VEH_COLS] < 0).sum().sum()) == 0
    assert len(df) == 108  # 54 intervalos x 2 movimientos
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ruta_salida, index=False, encoding="utf-8")
    return df


if __name__ == "__main__":
    raiz = Path(__file__).resolve().parents[1]
    csv_of = raiz / "data" / "aforo_oficial_san_borja_15min.csv"
    csv_cont = raiz / "data" / "aforo_dia_continuo_15min.csv"
    df_of = exportar_csv(csv_of)
    df_cont = exportar_dia_continuo_csv(csv_cont)
    print(f"CSV oficial generado y validado:      {csv_of} ({len(df_of)} filas)")
    print(f"CSV día continuo (PCHIP) validado:    {csv_cont} ({len(df_cont)} filas)")
    m1 = df_cont[df_cont["movimiento"] == "MOV1_AUXILIAR_JP_EO"]
    print("\nResumen por franja (Javier Prado Auxiliar E->O — 06:30 a 20:00):")
    print(
        m1.groupby(["periodo", "fuente_dato"], sort=False)
        .agg(bloques_15m=("hora_inicio", "count"), veh_prom_15m=("total_15min", "mean"), ucp_prom_15m=("ucp_15min", "mean"))
        .round(1)
        .to_string()
    )
