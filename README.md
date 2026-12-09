# PortaRisky

API para optimizar portafolios a partir de series de retornos diarios.

## Estructura

```
main.py              # Aplicación FastAPI (endpoints)
src/
  api_util.py        # Validaciones de entrada del endpoint
  optimizer.py       # Markowitz, Black-Litterman y CVaR (Rockafellar-Uryasev)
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

Detalle en [Metodología de optimización](#metodología-de-optimización).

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

## Metodología de optimización

### 1. Estimación de insumos

A partir del CSV se usan solo las fechas con dato en todos los activos
($T$ observaciones diarias, $N$ activos). Sea $r_{t,i}$ el retorno del activo
$i$ en el día $t$:

- **Retorno esperado** de cada activo: media aritmética diaria, anualizada con
  252 días hábiles.

  $$\mu_i = 252 \cdot \frac{1}{T}\sum_{t=1}^{T} r_{t,i}$$

- **Covarianza**: covarianza muestral diaria (con $T-1$ en el denominador),
  anualizada.

  $$\Sigma = 252 \cdot \widehat{\mathrm{Cov}}(r)$$

  La volatilidad de cada activo es $\sigma_i = \sqrt{\Sigma_{ii}}$
  (`asset_volatilities` en la respuesta).

### 2. Problema de optimización

El endpoint resuelve un problema de Markowitz (media-varianza): busca los pesos
$w$ que **maximizan el retorno esperado** sin superar el riesgo permitido.

$$
\begin{aligned}
\max_{w}\quad & w^\top \mu \
\text{s.a.}\quad & \sqrt{w^\top \Sigma\, w} \le \texttt{risk\_level} \
& \textstyle\sum_i w_i = 1 \
& 0 \le w_i \le \texttt{max\_weight} \quad \forall i
\end{aligned}
$$

- $w^\top \mu$ es el retorno esperado anual del portafolio.
- $\sqrt{w^\top \Sigma w}$ es su volatilidad anual: la métrica de riesgo.
- $w_i \ge 0$: solo posiciones largas, sin cortos ni apalancamiento.

La solución es un punto de la **frontera eficiente**: no hay otro portafolio
con las mismas restricciones que dé más retorno con igual o menor volatilidad.

### 3. Verificación de factibilidad

Antes de optimizar se comprueba que el problema tenga solución:

1. **Pesos:** con $N$ activos y pesos que suman 1, se necesita
   $\texttt{max\_weight} \cdot N \ge 1$.
2. **Riesgo:** se calcula el portafolio de **mínima volatilidad** con los mismos
   límites de peso,
   $\min_w \; w^\top \Sigma w$ s.a. $\sum_i w_i = 1,\ 0 \le w_i \le \texttt{max\_weight}$.
   Si su volatilidad es mayor que `risk_level`, ningún portafolio cumple la
   restricción. Ese valor se informa como `min_achievable_volatility`.

Si alguna falla, la API responde 422 en lugar de devolver un resultado
inválido.

### 4. Resolución numérica

El problema se resuelve con **SLSQP** (programación cuadrática secuencial,
`scipy.optimize.minimize`), que admite límites por variable y restricciones de
igualdad y desigualdad. Se parte del portafolio de mínima volatilidad, que
siempre cumple la restricción de riesgo. Al terminar, los pesos muy cercanos a
cero se fijan en 0 y se renormalizan para que sumen exactamente 1.

`risk_constraint_binding` indica si la solución usa todo el riesgo permitido.
Es `false` cuando `risk_level` supera la volatilidad del portafolio de máximo
retorno posible con esos límites de peso; en ese caso, subir `risk_level` no
cambia el resultado.

### 5. Métricas del resultado

Sobre los pesos óptimos se reportan:

- Retorno esperado y volatilidad anualizados, con los mismos $\mu$ y $\Sigma$.
- **Sharpe** con tasa libre de riesgo 0: $w^\top\mu \,/\, \sqrt{w^\top\Sigma w}$.
- **VaR y CVaR históricos diarios al 95 %**, calculados sobre la serie de
  retornos diarios del portafolio, $r_{p,t} = \sum_i w_i\, r_{t,i}$ (pesos fijos):
  - VaR: pérdida que no se superó en el 95 % de los días (cuantil 5 %, con signo positivo).
  - CVaR: pérdida promedio en el 5 % de peores días.

  Son informativos: no restringen la optimización.

### 6. Por qué este enfoque

Markowitz con volatilidad es el modelo que mejor calza con los insumos del
endpoint, y las alternativas evaluadas no mejoran el resultado:

- **Frente a Black-Litterman:** requiere pesos de mercado y views del
  inversionista, que el endpoint no recibe. Está implementado en
  [src/optimizer.py](src/optimizer.py) para cuando se disponga de ellos.
- **Frente a la optimización de CVaR (Rockafellar-Uryasev):** es viable con
  estos insumos, pero en una prueba con los datos de ejemplo llegó a un
  portafolio casi igual (retorno 21.1 % vs 21.2 %, con el mismo CVaR) y fuera de
  muestra ambos se degradaron igual. Además, al 95 % el CVaR depende de solo
  ~25 días de la muestra, le afectan las caídas por pago de dividendo y haría
  de `risk_level` un CVaR diario, menos intuitivo que una volatilidad anual.
  Está implementado en [src/optimizer.py](src/optimizer.py) (`min_cvar`,
  `efficient_cvar`) para uso futuro, pero no está habilitado en la API.

### 7. Limitaciones

- **Medias históricas:** el retorno esperado de cada activo es su promedio
  pasado, muy sensible al período de la muestra. Markowitz amplifica ese error
  y tiende a concentrar el portafolio en los activos con mejor desempeño
  reciente. `max_weight` limita esa concentración.
- **Supuestos estáticos:** se asume que $\mu$ y $\Sigma$ son constantes en el
  tiempo y que los pesos se rebalancean a diario.
- **Calidad de los datos:** con retornos de precio en lugar de retornos totales,
  los activos que pagan dividendos aparecen con menos retorno y más riesgo del
  real (ver [data_example/README.md](data_example/README.md)).
- **Sin costos:** no se consideran costos de transacción, impuestos ni
  restricciones de liquidez.
