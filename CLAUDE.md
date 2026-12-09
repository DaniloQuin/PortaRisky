# PortaRisky

API (FastAPI) de optimización de portafolios sobre series de retornos diarios.
El usuario trabaja en español: responder y documentar en español.

## Estructura

- `main.py` (raíz): app FastAPI y endpoints. Solo orquesta: valida, optimiza y arma la respuesta.
- `src/api_util.py`: validaciones previas a la optimización (`read_returns`, `check_max_weight`, `check_risk_level`). Lanzan `HTTPException` (400 archivo inválido, 422 parámetros inviables). Solo las llama el endpoint.
- `src/optimizer.py`: Markowitz (`min_volatility`, `max_sharpe`, `max_quadratic_utility`, `efficient_return`, `efficient_risk`, `efficient_frontier`) y Black-Litterman (`implied_returns`, `build_views`, `black_litterman`, `black_litterman_portfolio`). Optimización con `scipy.optimize.minimize` (SLSQP). También CVaR de Rockafellar-Uryasev (`min_cvar`, `efficient_cvar`, `scenario_cvar`, resultado `CVaRPortfolio`), resuelto como LP con `scipy.optimize.linprog`: implementado para uso futuro, **no habilitado en la API** hasta que el usuario lo pida.
- `src/risk.py`: volatilidad, beta, VaR y CVaR (histórico y paramétrico normal), `portfolio_returns`, `risk_summary`.
- `data_example/returns.csv`: ejemplo de entrada.
- `tests/`: suite de pytest.

Preferencia del usuario: el ejecutor de la API queda fuera de `src/`, y la lógica de validación va en módulos dentro de `src/`, no en el endpoint.

## Convenciones

- Entrada: CSV con fechas en la primera columna y un ticker por columna; retornos simples diarios en decimal. La primera fila puede venir vacía.
- Todo en decimal (0.12 = 12 %). Retornos esperados y covarianzas anualizados con 252 días.
- VaR y CVaR se reportan como pérdidas positivas.
- Hay dos cálculos de CVaR: `risk.cvar` (promedio bajo cuantil interpolado; el que informa la API) y `optimizer.scenario_cvar` (definición de Rockafellar-Uryasev, la que optimiza el LP). Difieren ~1 %; unificarlos si el CVaR se habilita en la API.
- `bounds` en el optimizador: `(lo, hi)` común, lista por activo, o `None` (permite cortos). Los pesos siempre suman 1.
- Las funciones de `risk.py` aceptan `Series` o `DataFrame` y descartan NaN por columna.

## Endpoint `POST /optimize-portfolio`

- `multipart/form-data`: `file` (CSV), `risk_level` (volatilidad anual máxima), `max_weight` (peso máximo por activo).
- Default elegido: Markowitz, maximizar retorno sujeto a volatilidad anualizada ≤ `risk_level`, solo largos, peso ≤ `max_weight` (`efficient_risk`). Se descartó Black-Litterman porque el endpoint no recibe pesos de mercado ni views, y VaR/CVaR como restricción porque son ruidosos con ~500 datos diarios (se informan en `result`, pero no restringen). Una prueba con los datos de ejemplo mostró que la optimización de CVaR llega a un portafolio casi igual al de Markowitz con el mismo riesgo.
- Respuesta: `optimal_portfolio` (`ticker: peso`, todos los activos, 6 decimales) y `optimization_parameters` (resumen de supuestos, `asset_expected_returns` y `asset_volatilities` por ticker, más `result` con métricas del portafolio). Documentada en `README.md` (respuesta y sección "Metodología de optimización"): mantener el README sincronizado si cambia la respuesta o el método.

## Ejecutar y probar

- Entorno virtual del proyecto: `env/`. Dependencias en `requirements.txt` (numpy, pandas, scipy, fastapi, python-multipart, uvicorn; pytest y httpx2 para pruebas).
- Servidor: `uvicorn main:app --reload`; docs en `/docs`.
- Tests: `python -m pytest` desde la raíz (configurado en `pytest.ini`). En `tests/`: `test_risk.py`, `test_optimizer.py`, `test_optimizer_cvar.py`, `test_api_util.py`, `test_api.py` (endpoint con `TestClient`, requiere `httpx2`). Datos sintéticos en `tests/helpers.py` (`make_returns`, `to_csv_bytes`); fixtures en `tests/conftest.py`. Agregar tests al cambiar comportamiento.

## Notas sobre los datos de ejemplo

- Retornos de ~2 años (2023-05 a 2025-05), 12 ETFs. SPY sirve como benchmark para la beta.
- Son retornos de precio, no totales (confirmado): BIL cae ~0.4 % el primer día hábil de cada mes (dividendo), con retorno esperado -0.01 % anual y volatilidad 1.4 %. CEMB también está subestimada. Detalle en `data_example/README.md`. Recomendar retornos totales al usuario.
- Markowitz con medias históricas tiende a concentrar (p. ej. mucho IAUM/VUG); `max_weight` lo mitiga.
