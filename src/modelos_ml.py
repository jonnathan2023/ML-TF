"""
Pipeline CRISP-DM de Generación Multi-Escenario y Modelado Predictivo (Machine Learning)
para la intersección Av. Javier Prado Este × Av. Aviación (San Borja, Lima).

Responsabilidades:
1. Generar en paralelo (SUMO + TraCI rápido) el dataset multi-escenario y multi-semilla:
   - Entrenamiento (Train): 3 escenarios cotidianos (Base_Jueves, Demanda_Baja, Demanda_Alta)
     × 3 franjas horarias × 4 semillas Poisson (semillas 1–4) = 36 corridas (108 horas).
   - Prueba Estándar (Test_Estandar): mismos 3 escenarios cotidianos × 3 franjas × 2 semillas
     nuevas nunca vistas (semillas 101–102) = 18 corridas (54 horas).
   - Prueba de Estrés (Test_Estres): 2 escenarios atípicos nunca vistos en entrenamiento
     (Estres_Tunel y Estres_Buses, franja mañana, semillas 201–202) = 4 corridas (12 horas).
2. Preparar variables causales sin fuga de datos (rezagos, tendencias, sensores de cola/velocidad,
   composición vehicular, sensores aguas arriba y hora cíclica; sin usar la etiqueta de escenario).
3. Entrenar y comparar los 5 modelos clásicos del curso (MLP, SVR, Random Forest, Árbol de Decisión, KNN)
   más HistGradientBoosting (familia LightGBM) frente a la línea base ingenua (Persistencia), usando
   validación cruzada agrupada por semilla.
4. Guardar métricas, predicciones, importancia por permutación y el modelo ganador (.joblib)
   para conectarlo al semáforo adaptativo en la Fase 3.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from aforo_oficial import construir_dataframe_aforo
from simulador_sumo import compilar_red_sumo, ejecutar_simulacion_y_extraer

warnings.filterwarnings("ignore", category=UserWarning)

ACCESOS_CONTROLADOS = ["JP_BAJA_EO", "JP_SUBE_OE", "AVI_IZQ_OE", "AVI_DER_EO"]

FEATURES_NUMERICAS = [
    "carga_ucp",
    "carga_ucp_lag1",
    "carga_ucp_lag2",
    "delta_ucp",
    "ucp_media_15m",
    "vel_media_kmh",
    "ocupacion_pct",
    "cola_detenidos_med",
    "espera_acum_med_s",
    "n_total",
    "n_buses",
    "n_moto",
    "prop_pesados",
    "puente_ocupacion_pct",
    "upstream_jp_ucp",
    "hora_sin",
    "hora_cos",
]
FEATURES_CATEGORICAS = ["acceso"]
ALL_FEATURES = FEATURES_NUMERICAS + FEATURES_CATEGORICAS


def _correr_tarea_sumo(args: tuple[str, str, str, int, str]) -> pd.DataFrame:
    """Worker aislado para ejecutar una corrida de SUMO en paralelo."""
    dir_sumo_str, escenario, periodo, semilla, split_name = args
    df_aforo = construir_dataframe_aforo()
    df_v, _ = ejecutar_simulacion_y_extraer(
        dir_sumo=Path(dir_sumo_str),
        df_aforo=df_aforo,
        periodo=periodo,
        dia_semana=escenario,
        semilla=semilla,
        ventana_s=300,
        usar_gui=False,
        modo_rapido_paralelo=True,
        limpiar_temp=True,
        extraer_viajes=False,
    )
    df_v["escenario"] = escenario
    df_v["split"] = split_name
    return df_v


def generar_dataset_escenarios(
    dir_sumo: Path,
    ruta_csv_out: Path,
    max_workers: int = 6,
) -> pd.DataFrame:
    """Genera el dataset completo multi-escenario y multi-semilla en paralelo."""
    compilar_red_sumo(dir_sumo)

    tareas: list[tuple[str, str, str, int, str]] = []
    escenarios_cotidianos = ["Base_Jueves", "Demanda_Baja", "Demanda_Alta"]
    periodos = ["manana", "mediodia", "tarde_noche"]

    # 1. Entrenamiento: semillas 1, 2, 3, 4 (36 corridas = 108 h simuladas)
    for esc in escenarios_cotidianos:
        for per in periodos:
            for sem in [1, 2, 3, 4]:
                tareas.append((str(dir_sumo), esc, per, sem, "Train"))

    # 2. Prueba Estándar: semillas 101, 102 nunca vistas (18 corridas = 54 h simuladas)
    for esc in escenarios_cotidianos:
        for per in periodos:
            for sem in [101, 102]:
                tareas.append((str(dir_sumo), esc, per, sem, "Test_Estandar"))

    # 3. Prueba de Estrés: escenarios atípicos nunca vistos en entrenamiento (4 corridas = 12 h)
    for esc in ["Estres_Tunel", "Estres_Buses"]:
        for sem in [201, 202]:
            tareas.append((str(dir_sumo), esc, "manana", sem, "Test_Estres"))

    t0 = time.time()
    print(f"Lanzando {len(tareas)} simulaciones SUMO en paralelo ({max_workers} workers)...")
    partes = []
    completadas = 0
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futuros = {pool.submit(_correr_tarea_sumo, t): t for t in tareas}
        for fut in as_completed(futuros):
            df_parte = fut.result()
            partes.append(df_parte)
            completadas += 1
            if completadas % 10 == 0 or completadas == len(tareas):
                print(f"  Progreso: {completadas}/{len(tareas)} corridas ({time.time() - t0:.1f}s)")

    df_all = pd.concat(partes, ignore_index=True)
    df_all = df_all.sort_values(
        ["split", "escenario", "periodo", "semilla", "inicio_s", "acceso"]
    ).reset_index(drop=True)

    ruta_csv_out.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(ruta_csv_out, index=False, encoding="utf-8")
    print(f"Dataset guardado en {ruta_csv_out} | {len(df_all):,} filas | {time.time() - t0:.1f}s")
    return df_all


def preparar_features_ml(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Aplica la fase de Preparación de Datos (CRISP-DM) sin fuga de información futura:
    - Filtra los 4 accesos principales controlados por semáforo.
    - Audita nulos, duplicados y rangos físicos.
    - Construye rezagos temporales (t-1, t-2), tendencia inmediata, promedio 15 min,
      composición vehicular y hora cíclica para predecir carga_ucp(t+1).
    """
    df = df_raw[df_raw["acceso"].isin(ACCESOS_CONTROLADOS)].copy()

    llave = ["split", "escenario", "periodo", "semilla", "acceso", "inicio_s"]
    n_inicial = len(df)
    n_nulos_raw = int(df.isna().sum().sum())
    n_duplicados = int(df.duplicated(subset=llave).sum())
    n_negativos = int((df["carga_ucp"] < 0).sum())

    if n_duplicados > 0:
        df = df.drop_duplicates(subset=llave)

    df = df.sort_values(llave).reset_index(drop=True)

    # Variables de composición y ciclo horario
    df["n_buses"] = df["n_corredor"] + df["n_bus_aviacion"]
    df["prop_pesados"] = (df["n_buses"] + df["n_camion"]) / df["n_total"].clip(lower=1)
    df["hora_sin"] = np.sin(2.0 * np.pi * df["minuto_dia"] / 1440.0)
    df["hora_cos"] = np.cos(2.0 * np.pi * df["minuto_dia"] / 1440.0)

    # Rezagos estrictamente causales dentro de cada simulación y acceso
    grp = df.groupby(["split", "escenario", "periodo", "semilla", "acceso"], sort=False)
    df["carga_ucp_lag1"] = grp["carga_ucp"].shift(1)
    df["carga_ucp_lag2"] = grp["carga_ucp"].shift(2)
    df["delta_ucp"] = df["carga_ucp"] - df["carga_ucp_lag1"]
    df["ucp_media_15m"] = (df["carga_ucp"] + df["carga_ucp_lag1"] + df["carga_ucp_lag2"]) / 3.0
    df["carga_ucp_t1"] = grp["carga_ucp"].shift(-1)

    df_model = df.dropna(subset=["carga_ucp_lag1", "carga_ucp_lag2", "carga_ucp_t1"]).reset_index(drop=True)

    auditoria = {
        "filas_4_accesos_brutas": n_inicial,
        "nulos_originales": n_nulos_raw,
        "duplicados_eliminados": n_duplicados,
        "valores_negativos": n_negativos,
        "filas_supervisadas_finales": len(df_model),
        "filas_train": int((df_model["split"] == "Train").sum()),
        "filas_test_estandar": int((df_model["split"] == "Test_Estandar").sum()),
        "filas_test_estres": int((df_model["split"] == "Test_Estres").sum()),
    }
    return df_model, auditoria


def _metricas(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1.0, None))) * 100.0)
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "R2": round(r2, 4), "MAPE_pct": round(mape, 2)}


def entrenar_y_comparar_modelos(
    df_raw: pd.DataFrame,
    dir_data: Path,
    dir_models: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Entrena los 5 modelos ML del curso, los compara en Test Estándar y Prueba de Estrés y guarda el ganador."""
    df_model, auditoria = preparar_features_ml(df_raw)

    df_train = df_model[df_model["split"] == "Train"].reset_index(drop=True)
    df_test_std = df_model[df_model["split"] == "Test_Estandar"].reset_index(drop=True)
    df_test_str = df_model[df_model["split"] == "Test_Estres"].reset_index(drop=True)
    df_tunel = df_test_str[df_test_str["escenario"] == "Estres_Tunel"].reset_index(drop=True)
    df_buses = df_test_str[df_test_str["escenario"] == "Estres_Buses"].reset_index(drop=True)

    X_tr, y_tr = df_train[ALL_FEATURES], df_train["carga_ucp_t1"].values
    groups_tr = df_train["semilla"].values
    X_std, y_std = df_test_std[ALL_FEATURES], df_test_std["carga_ucp_t1"].values
    X_str, y_str = df_test_str[ALL_FEATURES], df_test_str["carga_ucp_t1"].values
    X_tun, y_tun = df_tunel[ALL_FEATURES], df_tunel["carga_ucp_t1"].values
    X_bus, y_bus = df_buses[ALL_FEATURES], df_buses["carga_ucp_t1"].values

    preproc = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), FEATURES_NUMERICAS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), FEATURES_CATEGORICAS),
        ]
    )

    cv = GroupKFold(n_splits=4)

    especificaciones = [
        (
            "HistGradientBoosting (LightGBM)",
            HistGradientBoostingRegressor(random_state=42),
            {
                "model__max_iter": [150, 250],
                "model__learning_rate": [0.03, 0.05, 0.08],
                "model__max_depth": [4, 6, 8],
                "model__min_samples_leaf": [15, 25],
                "model__l2_regularization": [0.0, 1.0],
            },
        ),
        (
            "MLP (Red Neuronal)",
            MLPRegressor(max_iter=400, early_stopping=True, n_iter_no_change=15, random_state=42),
            {"model__hidden_layer_sizes": [(64, 32), (128, 64)], "model__alpha": [0.001, 0.01]},
        ),
        (
            "SVR (RBF)",
            SVR(kernel="rbf"),
            {"model__C": [10.0, 50.0, 100.0], "model__epsilon": [1.0, 2.0]},
        ),
        (
            "Random Forest",
            RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
            {"model__max_depth": [10, 16, None], "model__min_samples_leaf": [2, 5]},
        ),
        (
            "Árbol de Decisión",
            DecisionTreeRegressor(random_state=42),
            {"model__max_depth": [6, 8, 12], "model__min_samples_leaf": [5, 10]},
        ),
        (
            "KNN",
            KNeighborsRegressor(weights="distance"),
            {"model__n_neighbors": [9, 15, 25]},
        ),
    ]

    resultados = []
    # 0. Línea base ingenua: Persistencia (predecir que t+1 será igual a t)
    m_std_p = _metricas(y_std, df_test_std["carga_ucp"].values)
    m_str_p = _metricas(y_str, df_test_str["carga_ucp"].values)
    m_tun_p = _metricas(y_tun, df_tunel["carga_ucp"].values)
    m_bus_p = _metricas(y_bus, df_buses["carga_ucp"].values)
    resultados.append({
        "Modelo": "Línea Base (Persistencia t+1 = t)",
        "MAE_Test": m_std_p["MAE"],
        "RMSE_Test": m_std_p["RMSE"],
        "R2_Test": m_std_p["R2"],
        "MAPE_Test_pct": m_std_p["MAPE_pct"],
        "MAE_Estres": m_str_p["MAE"],
        "R2_Estres": m_str_p["R2"],
        "MAE_Tunel": m_tun_p["MAE"],
        "MAE_Buses": m_bus_p["MAE"],
        "Hiperparametros": "Sin entrenamiento (regla ingenua)",
    })

    modelos_entrenados: dict[str, Pipeline] = {}
    pred_std_map: dict[str, np.ndarray] = {"Persistencia": df_test_std["carga_ucp"].values}
    pred_str_map: dict[str, np.ndarray] = {"Persistencia": df_test_str["carga_ucp"].values}

    for nombre, estimador, param_grid in especificaciones:
        t0 = time.time()
        pipe = Pipeline([("prep", preproc), ("model", estimador)])
        gs = GridSearchCV(
            pipe,
            param_grid=param_grid,
            scoring="neg_mean_absolute_error",
            cv=cv,
            n_jobs=-1,
        )
        gs.fit(X_tr, y_tr, groups=groups_tr)
        best_pipe = gs.best_estimator_
        modelos_entrenados[nombre] = best_pipe

        p_std = best_pipe.predict(X_std)
        p_str = best_pipe.predict(X_str)
        p_tun = best_pipe.predict(X_tun)
        p_bus = best_pipe.predict(X_bus)

        pred_std_map[nombre] = p_std
        pred_str_map[nombre] = p_str

        m_std = _metricas(y_std, p_std)
        m_str = _metricas(y_str, p_str)
        m_tun = _metricas(y_tun, p_tun)
        m_bus = _metricas(y_bus, p_bus)

        params_limpios = ", ".join(f"{k.replace('model__', '')}={v}" for k, v in gs.best_params_.items())
        resultados.append({
            "Modelo": nombre,
            "MAE_Test": m_std["MAE"],
            "RMSE_Test": m_std["RMSE"],
            "R2_Test": m_std["R2"],
            "MAPE_Test_pct": m_std["MAPE_pct"],
            "MAE_Estres": m_str["MAE"],
            "R2_Estres": m_str["R2"],
            "MAE_Tunel": m_tun["MAE"],
            "MAE_Buses": m_bus["MAE"],
            "Hiperparametros": params_limpios,
        })
        print(
            f"  {nombre:<20} | Test MAE={m_std['MAE']:5.2f} R2={m_std['R2']:.4f} | "
            f"Estrés MAE={m_str['MAE']:5.2f} R2={m_str['R2']:.4f} ({time.time() - t0:.1f}s)"
        )

    df_res = pd.DataFrame(resultados).sort_values("MAE_Test").reset_index(drop=True)

    # Seleccionar modelo ML ganador (menor MAE en Test Estándar entre los 5 modelos ML)
    df_ml_only = df_res[df_res["Modelo"] != "Línea Base (Persistencia t+1 = t)"]
    nombre_ganador = str(df_ml_only.iloc[0]["Modelo"])
    modelo_ganador = modelos_entrenados[nombre_ganador]

    # Importancia por permutación del modelo ganador en Test Estándar
    perm = permutation_importance(
        modelo_ganador,
        X_std,
        y_std,
        n_repeats=10,
        random_state=42,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )
    df_imp = pd.DataFrame({
        "variable": ALL_FEATURES,
        "importancia_mae": np.round(perm.importances_mean, 3),
        "std_mae": np.round(perm.importances_std, 3),
    }).sort_values("importancia_mae", ascending=False).reset_index(drop=True)

    # Guardar predicciones detalladas del modelo ganador y persistencia para gráficos claros
    df_pred_std = df_test_std[
        ["split", "escenario", "periodo", "semilla", "inicio_s", "hora_reloj", "acceso", "carga_ucp", "carga_ucp_t1"]
    ].copy()
    df_pred_std["pred_ganador"] = np.round(pred_std_map[nombre_ganador], 2)
    df_pred_std["pred_persistencia"] = df_pred_std["carga_ucp"]

    df_pred_str = df_test_str[
        ["split", "escenario", "periodo", "semilla", "inicio_s", "hora_reloj", "acceso", "carga_ucp", "carga_ucp_t1"]
    ].copy()
    df_pred_str["pred_ganador"] = np.round(pred_str_map[nombre_ganador], 2)
    df_pred_str["pred_persistencia"] = df_pred_str["carga_ucp"]

    df_pred = pd.concat([df_pred_std, df_pred_str], ignore_index=True)

    dir_data.mkdir(parents=True, exist_ok=True)
    dir_models.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(dir_data / "resultados_modelos_ml.csv", index=False, encoding="utf-8")
    df_imp.to_csv(dir_data / "importancia_variables_ml.csv", index=False, encoding="utf-8")
    df_pred.to_csv(dir_data / "predicciones_test_ml.csv", index=False, encoding="utf-8")

    artefacto = {
        "nombre_modelo": nombre_ganador,
        "pipeline": modelo_ganador,
        "features_numericas": FEATURES_NUMERICAS,
        "features_categoricas": FEATURES_CATEGORICAS,
        "auditoria": auditoria,
        "metricas_ganador": df_ml_only.iloc[0].to_dict(),
    }
    joblib.dump(artefacto, dir_models / "mejor_modelo_ucp.joblib")
    print(f"\nModelo ganador guardado: {nombre_ganador} -> {dir_models / 'mejor_modelo_ucp.joblib'}")
    return df_res, df_imp, df_pred, auditoria


if __name__ == "__main__":
    raiz = Path(__file__).resolve().parents[1]
    dir_sumo = raiz / "sumo"
    dir_data = raiz / "data"
    dir_models = raiz / "models"
    ruta_ds = dir_data / "dataset_ml_escenarios_5min.csv"

    if ruta_ds.exists():
        print(f"Cargando dataset existente: {ruta_ds}")
        df_raw = pd.read_csv(ruta_ds)
    else:
        df_raw = generar_dataset_escenarios(dir_sumo, ruta_ds, max_workers=6)

    df_res, df_imp, _, aud = entrenar_y_comparar_modelos(df_raw, dir_data, dir_models)
    print("\nAuditoría CRISP-DM:", aud)
    print("\nResultados comparativos:")
    print(df_res[["Modelo", "MAE_Test", "RMSE_Test", "R2_Test", "MAE_Estres", "R2_Estres"]].to_string(index=False))
    print("\nTop 8 variables más influyentes:")
    print(df_imp.head(8).to_string(index=False))
