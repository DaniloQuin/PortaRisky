# PortaRisky

API para optimizar portafolios a partir de series de retornos diarios.

## Estructura

```
main.py              # Aplicación FastAPI (endpoints)
src/
  api_util.py        # Validaciones de entrada del endpoint
  optimizer.py       # Markowitz y Black-Litterman
  risk.py            # Volatilidad, beta, VaR y CVaR
tests/               # Tests (pytest)
```

## Instalación

Requiere Python 3.10+. Desde la raíz del proyecto:

**Windows (PowerShell)**

```powershell
python -m venv env
.\env\Scripts\Activate.ps1
pip install -r requirements.txt
```

Si PowerShell bloquea el script de activación, ejecuta antes
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

**Windows (cmd)**

```bat
python -m venv env
env\Scripts\activate.bat
pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
```

## Ejecutar la API

Desde la raíz del proyecto, con el entorno activado (igual en todos los
sistemas):

```
uvicorn main:app --reload
```

La API queda en `http://127.0.0.1:8000`. La documentación interactiva, donde se
puede probar el endpoint desde el navegador, está en `http://127.0.0.1:8000/docs`.

## Tests

Desde la raíz del proyecto, con el entorno activado (igual en todos los
sistemas):

```
python -m pytest
```

## `POST /optimize-portfolio`

Busca el portafolio de **máximo retorno esperado** cuya volatilidad anualizada
no supere `risk_level`, con ningún activo por encima de `max_weight`.

- **Modelo:** Markowitz (media-varianza).
- **Restricciones:** los pesos suman 1, solo posiciones largas (sin cortos), cada peso ≤ `max_weight`, volatilidad anualizada ≤ `risk_level`.
- **Estimadores:** retorno esperado = media aritmética histórica × 252; covarianza = covarianza muestral × 252.

### Request

Formato `multipart/form-data`:

| Campo        | Tipo    | Descripción |
|--------------|---------|-------------|
| `file`       | archivo | CSV de retornos diarios. Ver formato abajo. |
| `risk_level` | float   | Volatilidad anualizada máxima, en decimal (`0.12` = 12 %). Debe ser > 0. |
| `max_weight` | float   | Peso máximo por activo, en decimal (`0.30` = 30 %). Entre 0 (excluido) y 1. |

**Formato del CSV:** la primera columna son fechas (`YYYY-MM-DD`) y cada
columna siguiente es un activo, con el ticker en el encabezado. Los valores son
retornos simples diarios en decimal (`0.012` = 1.2 %). Ejemplo:
[data_example/returns.csv](data_example/returns.csv).

```
,SPY US Equity,QQQM US Equity,BIL US Equity
2023-05-16,-0.0067,0.0010,-0.0001
2023-05-17,0.0121,0.0118,0.0002
```

Conviene usar **retornos totales** (que incluyen dividendos): con retornos de
precio, los activos que pagan dividendos aparecen con menos retorno y más
riesgo del real. Ver [data_example/README.md](data_example/README.md).

Solo se usan las fechas con dato en **todos** los activos. Se necesitan al
menos 2 activos y 60 fechas completas.

### Ejemplo

**Windows (PowerShell)**: usar `curl.exe`, porque `curl` es un alias de
`Invoke-WebRequest`.

```powershell
curl.exe -X POST http://127.0.0.1:8000/optimize-portfolio `
  -F "file=@data_example/returns.csv" `
  -F "risk_level=0.12" `
  -F "max_weight=0.3"
```

**Windows (cmd)**

```bat
curl -X POST http://127.0.0.1:8000/optimize-portfolio ^
  -F "file=@data_example/returns.csv" ^
  -F "risk_level=0.12" ^
  -F "max_weight=0.3"
```

**macOS / Linux**

```bash
curl -X POST http://127.0.0.1:8000/optimize-portfolio \
  -F "file=@data_example/returns.csv" \
  -F "risk_level=0.12" \
  -F "max_weight=0.3"
```

### Response (200)

```json
{
  "optimal_portfolio": {
    "SPY US Equity": 0.0,
    "QQQM US Equity": 0.064879,
    "VUG US Equity": 0.3,
    "IAUM US Equity": 0.3,
    "FLIN US Equity": 0.292777,
    "BIL US Equity": 0.042344
  },
  "optimization_parameters": {
    "model": "Markowitz (media-varianza)",
    "objective": "maximizar retorno esperado",
    "risk_metric": "volatilidad anualizada",
    "risk_level": 0.12,
    "max_weight": 0.3,
    "constraints": [
      "suma de pesos = 1",
      "solo posiciones largas (peso >= 0)",
      "peso por activo <= 0.3",
      "volatilidad anualizada <= 0.12"
    ],
    "expected_return_estimator": "media aritmetica historica anualizada",
    "covariance_estimator": "covarianza muestral anualizada",
    "periods_per_year": 252,
    "universe": ["SPY US Equity", "QQQM US Equity", "..."],
    "n_assets": 12,
    "n_observations": 501,
    "sample_start": "2023-05-16",
    "sample_end": "2025-05-14",
    "asset_expected_returns": {
      "SPY US Equity": 0.191027,
      "QQQM US Equity": 0.254278,
      "VUG US Equity": 0.265378,
      "IAUM US Equity": 0.238968,
      "FLIN US Equity": 0.152498,
      "BIL US Equity": -0.000095
    },
    "asset_volatilities": {
      "SPY US Equity": 0.165337,
      "QQQM US Equity": 0.212013,
      "VUG US Equity": 0.209577,
      "IAUM US Equity": 0.15228,
      "FLIN US Equity": 0.146401,
      "BIL US Equity": 0.013944
    },
    "min_achievable_volatility": 0.05309,
    "risk_constraint_binding": true,
    "result": {
      "expected_return": 0.212445,
      "volatility": 0.12,
      "sharpe_rf0": 1.7704,
      "var_95_daily_historical": 0.011022,
      "cvar_95_daily_historical": 0.016315
    }
  }
}
```

*(Ejemplo abreviado: la respuesta real incluye todos los activos del CSV.)*

#### `optimal_portfolio`

Diccionario `ticker: peso` con **todos** los activos del CSV, incluso los de
peso 0. Los pesos están en decimal, redondeados a 6 decimales, y suman 1.

#### `optimization_parameters`

Resumen de los insumos y supuestos de la optimización.

| Campo | Descripción |
|-------|-------------|
| `model` | Modelo de optimización usado. |
| `objective` | Criterio optimizado. |
| `risk_metric` | Métrica de riesgo que restringe `risk_level`. |
| `risk_level`, `max_weight` | Parámetros recibidos. |
| `constraints` | Restricciones aplicadas, en texto. |
| `expected_return_estimator`, `covariance_estimator` | Cómo se estimaron los retornos esperados y la covarianza. |
| `periods_per_year` | Factor de anualización (252 días hábiles). |
| `universe` | Tickers considerados, en el orden del CSV. |
| `n_assets` | Cantidad de activos. |
| `n_observations` | Fechas usadas (con dato en todos los activos). |
| `sample_start`, `sample_end` | Primera y última fecha de la muestra. |
| `asset_expected_returns` | Diccionario `ticker: retorno esperado anualizado` que usó el optimizador, para todos los activos. |
| `asset_volatilities` | Diccionario `ticker: volatilidad anualizada` (raíz de la diagonal de la covarianza), para todos los activos. |
| `min_achievable_volatility` | Menor volatilidad posible con este `max_weight`. Un `risk_level` menor es inviable. |
| `risk_constraint_binding` | `true` si el portafolio usa todo el riesgo permitido. `false` indica que `risk_level` es mayor que el riesgo del portafolio de máximo retorno, por lo que subirlo no cambia el resultado. |
| `result` | Métricas del portafolio óptimo (ver abajo). |

#### `optimization_parameters.result`

| Campo | Descripción |
|-------|-------------|
| `expected_return` | Retorno esperado anualizado. |
| `volatility` | Volatilidad anualizada. |
| `sharpe_rf0` | Ratio de Sharpe con tasa libre de riesgo 0. |
| `var_95_daily_historical` | VaR histórico diario al 95 %, como pérdida positiva: en el 95 % de los días la pérdida no superó este valor. |
| `cvar_95_daily_historical` | CVaR histórico diario al 95 %: pérdida promedio del 5 % de peores días. |

Todos los valores están en decimal (`0.12` = 12 %). El retorno esperado se basa
en medias históricas, así que conviene leerlo como referencia y no como
pronóstico.

### Errores

Los errores responden `{"detail": ...}`.

| Código | Causa |
|--------|-------|
| 400 | El CSV no se puede leer, la primera columna no son fechas, hay valores no numéricos, hay menos de 2 activos o menos de 60 fechas completas. |
| 422 | Faltan parámetros o están fuera de rango (`risk_level` ≤ 0, `max_weight` fuera de (0, 1]). |
| 422 | `max_weight` × n° de activos < 1: no se puede invertir el 100 %. |
| 422 | `risk_level` es menor que `min_achievable_volatility`. El mensaje indica ese mínimo. |
| 422 | El optimizador no convergió. |
