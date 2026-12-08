# Datos de ejemplo

`returns.csv`: retornos simples diarios de 12 ETFs de EE. UU., del 2023-05-15 al
2025-05-14 (501 fechas con datos; la primera fila viene vacía). Sirve para
probar la API y los módulos de `src/`, no como base para decisiones de inversión.

## Hallazgos

### 1. Son retornos de precio, no retornos totales

Los retornos no incluyen los dividendos: el día en que un ETF paga, su precio
cae por el monto pagado y el CSV registra esa caída como una pérdida.

La evidencia más clara es **BIL** (ETF de letras del Tesoro de 1 a 3 meses):

| Métrica (BIL) | En el CSV | Esperable con retorno total |
|---|---|---|
| Retorno acumulado en 2 años | -0.04 % | ~10 % (tasas de ~5 % anual) |
| Retorno esperado anualizado | -0.01 % | ~5 % |
| Volatilidad anualizada | 1.4 % | ~0.1–0.3 % |

- 23 de las 24 caídas mayores a 0.3 % ocurren el **primer día hábil del mes**,
  y son de ~0.4 %: coinciden con el dividendo mensual (~5 % / 12).
- El resto de los días BIL sube en promedio 0.023 % diario, que es el
  devengo de intereses que luego se paga como dividendo.

**CEMB** (bonos corporativos emergentes, también con dividendo mensual) muestra
lo mismo: un retorno esperado de 1.5 % anual (2.7 % acumulado en 2 años), por
debajo de su rendimiento por cupones. Varias de sus peores caídas caen a inicio
de mes (2023-08-01, 2023-10-02), lo que es consistente con pagos de dividendo.

Los ETFs de acciones (SPY, VUG, XLY, etc.) también pagan dividendos, pero
trimestrales y más chicos (~0.3–1.5 % anual), así que el efecto es menor.

### 2. Consecuencias en los resultados

- **Retornos esperados subestimados**, sobre todo en BIL y CEMB. El optimizador,
  que maximiza retorno, tiende a dejarlos fuera o con poco peso.
- **Riesgo sobrestimado en renta fija**: las caídas por dividendo inflan la
  volatilidad, el VaR y el CVaR. Por ejemplo, el CVaR diario al 95 % de BIL
  (0.35 %) son esencialmente los días de pago.
- **Beta y correlaciones** casi no se ven afectadas, porque los pagos son pocos
  días aislados.

### 3. Otras observaciones

- **Muestra corta (2 años) y alcista**: las medias históricas (p. ej. VUG 26.5 %,
  QQQM 25.4 %, IAUM 23.9 % anual) reflejan este período y no son un pronóstico.
  Por eso Markowitz concentra el portafolio en pocos activos; `max_weight` lo
  limita.
- La mínima varianza sin límite de peso es ~98 % BIL. Con retornos totales BIL
  seguiría siendo el activo de menor riesgo, pero con retorno positivo.

## Recomendación

Para resultados realistas, usar **retornos totales**: precios ajustados por
dividendos o índices total return.
