"""
Pipeline: Series de Tiempo
Variables: consumo, presion, cloro por estacion
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings

from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit

warnings.filterwarnings("ignore")


# -----------------------------------------------------------------------
# 1. CARGA Y ESTRUCTURACION
# -----------------------------------------------------------------------

def load_and_structure(filepath: str, fecha_col: str, valor_col: str,
                       estacion_col: str = None, variable_col: str = None) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    df[fecha_col] = pd.to_datetime(df[fecha_col])
    df = df.sort_values(fecha_col).reset_index(drop=True)
    df = df.rename(columns={fecha_col: "fecha", valor_col: "valor"})
    if estacion_col:
        df = df.rename(columns={estacion_col: "estacion_id"})
    if variable_col:
        df = df.rename(columns={variable_col: "variable"})
    return df


# -----------------------------------------------------------------------
# 2. LIMPIEZA
# -----------------------------------------------------------------------

def clean(df: pd.DataFrame, invalid_values: list = None,
          fecha_col: str = "fecha", valor_col: str = "valor") -> pd.DataFrame:
    if invalid_values:
        df[valor_col] = df[valor_col].replace(invalid_values, np.nan)

    n_before = len(df)
    df = df.drop_duplicates(subset=[fecha_col])
    df = df.dropna(subset=[valor_col])
    n_after = len(df)

    print(f"[limpieza] filas eliminadas: {n_before - n_after}")
    return df.reset_index(drop=True)


# -----------------------------------------------------------------------
# 3. EDA
# -----------------------------------------------------------------------

def eda(df: pd.DataFrame, titulo: str = "Serie temporal") -> None:
    fig, axes = plt.subplots(2, 1, figsize=(14, 7))

    axes[0].plot(df["fecha"], df["valor"], linewidth=0.8, color="steelblue")
    axes[0].set_title(titulo)
    axes[0].set_ylabel("Valor")
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[0].tick_params(axis="x", rotation=30)

    axes[1].boxplot(df["valor"].dropna(), vert=False)
    axes[1].set_title("Distribucion de valores")
    axes[1].set_xlabel("Valor")

    plt.tight_layout()
    plt.show()

    print(df["valor"].describe().to_string())


# -----------------------------------------------------------------------
# 4. DESCOMPOSICION
# -----------------------------------------------------------------------

def decompose(df: pd.DataFrame, period: int = 12,
              model: str = "additive") -> object:
    series = df.set_index("fecha")["valor"].dropna()
    result = seasonal_decompose(series, model=model, period=period)
    result.plot()
    plt.suptitle("Descomposicion de la serie", y=1.01)
    plt.tight_layout()
    plt.show()
    return result


# -----------------------------------------------------------------------
# 5. TEST DE ESTACIONARIEDAD
# -----------------------------------------------------------------------

def check_stationarity(series: pd.Series, alpha: float = 0.05) -> bool:
    result = adfuller(series.dropna())
    p_value = result[1]
    adf_stat = result[0]

    print(f"[ADF] estadistico: {adf_stat:.4f}  |  p-value: {p_value:.4f}")

    if p_value <= alpha:
        print("[ADF] serie ESTACIONARIA")
        return True
    else:
        print("[ADF] serie NO estacionaria — aplicar diferenciacion")
        return False


def make_stationary(df: pd.DataFrame, d: int = 1) -> pd.DataFrame:
    df = df.copy()
    df["valor_diff"] = df["valor"]
    for _ in range(d):
        df["valor_diff"] = df["valor_diff"].diff()
    df = df.dropna().reset_index(drop=True)
    print(f"[diferenciacion] d={d} aplicado")
    return df


# -----------------------------------------------------------------------
# 6. FEATURE ENGINEERING
# -----------------------------------------------------------------------

def engineer_features(df: pd.DataFrame, lags: list = None,
                      rolling_windows: list = None) -> pd.DataFrame:
    df = df.copy()

    if lags is None:
        lags = [1, 2, 3]
    if rolling_windows is None:
        rolling_windows = [3, 7]

    for lag in lags:
        df[f"lag_{lag}"] = df["valor"].shift(lag)

    for w in rolling_windows:
        df[f"rolling_mean_{w}"] = df["valor"].rolling(w).mean()
        df[f"rolling_std_{w}"] = df["valor"].rolling(w).std()

    df["mes"] = df["fecha"].dt.month
    df["dia_semana"] = df["fecha"].dt.dayofweek

    n_before = len(df)
    df = df.dropna().reset_index(drop=True)
    print(f"[features] {n_before - len(df)} filas descartadas por NaN en lags/rolling")
    print(f"[features] columnas generadas: {[c for c in df.columns if c not in ['fecha', 'valor', 'estacion_id', 'variable']]}")
    return df


# -----------------------------------------------------------------------
# 7. MODELADO
# -----------------------------------------------------------------------

def fit_arima(series: pd.Series, order: tuple = (1, 1, 1)) -> object:
    model = ARIMA(series, order=order)
    model_fit = model.fit()
    print(model_fit.summary())
    return model_fit


def forecast_arima(model_fit, steps: int = 30) -> pd.Series:
    forecast = model_fit.forecast(steps=steps)
    return forecast


def fit_random_forest(df: pd.DataFrame, feature_cols: list,
                      target_col: str = "valor",
                      n_splits: int = 5) -> tuple:
    X = df[feature_cols].values
    y = df[target_col].values

    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = []

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_val)

        mae = mean_absolute_error(y_val, preds)
        rmse = np.sqrt(mean_squared_error(y_val, preds))
        scores.append({"fold": fold + 1, "mae": mae, "rmse": rmse})

    results = pd.DataFrame(scores)
    print("[RF cross-val]")
    print(results.to_string(index=False))
    print(f"  MAE medio:  {results['mae'].mean():.4f}")
    print(f"  RMSE medio: {results['rmse'].mean():.4f}")

    model_final = RandomForestRegressor(n_estimators=100, random_state=42)
    model_final.fit(X, y)
    return model_final, results


# -----------------------------------------------------------------------
# 8. EVALUACION
# -----------------------------------------------------------------------

def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-9))) * 100

    metrics = {"MAE": mae, "RMSE": rmse, "MAPE(%)": mape}
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    return metrics


# -----------------------------------------------------------------------
# 9. DETECCION DE ANOMALIAS
# -----------------------------------------------------------------------

def detect_anomalies(df: pd.DataFrame, y_true: np.ndarray,
                     y_pred: np.ndarray, threshold_std: float = 2.0) -> pd.DataFrame:
    residuals = y_true - y_pred
    threshold = threshold_std * residuals.std()

    anomaly_mask = np.abs(residuals) > threshold
    anomaly_df = df.loc[anomaly_mask, ["fecha", "valor"]].copy()
    anomaly_df["residual"] = residuals[anomaly_mask]

    print(f"[anomalias] umbral: {threshold:.4f}  |  detectadas: {anomaly_mask.sum()}")
    return anomaly_df


# -----------------------------------------------------------------------
# 10. VISUALIZACION FINAL
# -----------------------------------------------------------------------

def plot_results(df: pd.DataFrame, y_true: np.ndarray,
                 y_pred: np.ndarray, anomalies: pd.DataFrame = None,
                 titulo: str = "Prediccion vs Real") -> None:
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    fechas = df["fecha"].values

    axes[0].plot(fechas, y_true, label="Real", linewidth=0.9, color="steelblue")
    axes[0].plot(fechas, y_pred, label="Prediccion", linewidth=0.9,
                 color="orange", linestyle="--")
    if anomalies is not None and len(anomalies) > 0:
        axes[0].scatter(anomalies["fecha"], anomalies["valor"],
                        color="red", zorder=5, label="Anomalia", s=30)
    axes[0].set_title(titulo)
    axes[0].legend()
    axes[0].set_ylabel("Valor")

    residuals = y_true - y_pred
    axes[1].axhline(0, color="gray", linewidth=0.8, linestyle="--")
    axes[1].plot(fechas, residuals, color="purple", linewidth=0.7)
    axes[1].set_title("Residuos")
    axes[1].set_ylabel("Error")

    plt.tight_layout()
    plt.show()


# -----------------------------------------------------------------------
# EJEMPLO DE USO
# -----------------------------------------------------------------------

def run_pipeline(filepath: str, fecha_col: str, valor_col: str,
                 estacion_id: str = None, variable: str = None,
                 period: int = 12, arima_order: tuple = (1, 1, 1),
                 lags: list = None, rolling_windows: list = None) -> None:

    print("=" * 60)
    print("PIPELINE SERIES DE TIEMPO")
    print("=" * 60)

    # 1. Carga
    df = load_and_structure(filepath, fecha_col, valor_col)

    # Filtrar por estacion/variable si aplica
    if estacion_id and "estacion_id" in df.columns:
        df = df[df["estacion_id"] == estacion_id].copy()
    if variable and "variable" in df.columns:
        df = df[df["variable"] == variable].copy()

    print(f"[carga] shape: {df.shape}")

    # 2. Limpieza
    df = clean(df, invalid_values=[-999, -1])

    # 3. EDA
    eda(df, titulo=f"Serie: {variable or valor_col}")

    # 4. Descomposicion
    decompose(df, period=period)

    # 5. Estacionariedad
    is_stationary = check_stationarity(df["valor"])
    if not is_stationary:
        df = make_stationary(df, d=1)
        df["valor"] = df["valor_diff"]

    # 6. Features
    if lags is None:
        lags = [1, 2, 3]
    if rolling_windows is None:
        rolling_windows = [3, 7]

    df = engineer_features(df, lags=lags, rolling_windows=rolling_windows)

    feature_cols = [c for c in df.columns
                    if c.startswith("lag_") or c.startswith("rolling_")
                    or c in ["mes", "dia_semana"]]

    # 7. Modelo
    model, cv_results = fit_random_forest(df, feature_cols)

    y_pred = model.predict(df[feature_cols].values)
    y_true = df["valor"].values

    # 8. Evaluacion
    print("\n[metricas finales]")
    evaluate(y_true, y_pred)

    # 9. Anomalias
    anomalies = detect_anomalies(df, y_true, y_pred)

    # 10. Visualizacion
    plot_results(df, y_true, y_pred, anomalies)

    print("\n[pipeline completado]")
    return df, model, anomalies


# -----------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------

if __name__ == "__main__":
    # Ajusta los parametros segun tu dataset
    run_pipeline(
        filepath="datathon/outputs/dataset_limpio.csv",
        fecha_col="fecha",
        valor_col="valor",
        variable="consumo",
        period=12,
        lags=[1, 2, 3, 7],
        rolling_windows=[3, 7, 14],
    )
