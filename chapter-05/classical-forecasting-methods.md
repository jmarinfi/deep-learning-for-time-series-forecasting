# Capítulo 5: Revisión de Métodos Simples y Clásicos de Forecasting

## Introducción

Hay que entender los métodos clásicos de predicción de series temporales porque nos servirán como benchmarks para compararlos con modelos más avanzados. Aunque los métodos de machine learning y deep learning pueden lograr resultados impresionantes, en muchos problemas de forecasting los métodos clásicos como SARIMA y exponential smoothing superan a métodos más sofisticados.

## Métodos de Predicción Simples (Baseline)

Los métodos de predicción simple nos servirán de baseline para compararlos con otros modelos más avanzados, y por lo tanto, deben ser **simples**, **rápidos** y **repetibles**.

### Estrategias de Forecasting

Estas estrategias simples pueden ser:

- **Naive (persistencia)**: Usando valores de observaciones directamente
  - Consiste en usar la observación previa directamente como forecast sin ningún cambio
  - También llamado "persistence forecast" porque la observación previa se persiste
  - Para datos estacionales, se puede usar la observación del mismo tiempo en el ciclo previo
  - Ejemplo: Dada la serie `[1, 2, 3, 4, 5, 6, 7, 8, 9]`, podemos persistir el último valor (9) o cualquier valor previo

- **Average (promedio)**: Usando algún estadístico calculado en observaciones previas
  - Se promedian todas las observaciones previas usando la media o la mediana
  - Podemos limitar el promedio a las últimas *n* observaciones
  - Para datos estacionales, podemos promediar las últimas *n* observaciones en el mismo punto del ciclo
  - Ejemplo: Para una serie con ciclo de 3 pasos `[1, 2, 3, 1, 2, 3, 1, 2, 3]`, podemos usar ventanas de diferentes tamaños

## ARIMA y SARIMA

**ARIMA** (AutoRegressive Integrated Moving Average) es un método de predicción de series temporales univariadas que puede manejar tendencias, pero no componente estacional.

### Componentes de ARIMA

El modelo ARIMA se denota como **ARIMA(p, d, q)** donde:

- **AR (AutoRegression)**: Modelo que usa la relación de dependencia entre una observación y un número de observaciones retrasadas (parámetro *p*)
- **I (Integrated)**: Uso de diferenciación de observaciones para hacer la serie temporal estacionaria, eliminando tendencia y estacionalidad (parámetro *d*)
- **MA (Moving Average)**: Modelo que usa la dependencia entre una observación y errores residuales de un modelo de media móvil aplicado a observaciones retrasadas (parámetro *q*)

### SARIMA (Seasonal ARIMA)

**SARIMA** es la extensión que sí maneja el componente estacional. Añade tres nuevos hiperparámetros para especificar la autorregresión (AR), diferenciación (I) y media móvil (MA) para el componente estacional de la serie, además de un parámetro adicional para el período de estacionalidad.

#### Notación de SARIMA

El modelo se denota como **SARIMA(p, d, q)(P, D, Q)m** donde:

**Elementos de tendencia:**

- *p*: Orden de autorregresión de tendencia
- *d*: Orden de diferenciación de tendencia
- *q*: Orden de media móvil de tendencia

**Elementos estacionales:**

- *P*: Orden de autorregresión estacional
- *D*: Orden de diferenciación estacional
- *Q*: Orden de media móvil estacional
- *m*: Número de pasos temporales para un único período estacional

El parámetro *m* influencia a *P*, *D* y *Q*. Por ejemplo, *m* = 12 para datos mensuales sugiere un ciclo estacional anual.

### Configuración de SARIMA

- Los elementos de tendencia pueden elegirse mediante análisis cuidadoso de gráficos ACF y PACF observando correlaciones en pasos temporales recientes (1, 2, 3)
- Los parámetros estacionales se pueden determinar analizando ACF y PACF en pasos temporales estacionales
- Alternativamente, se puede usar grid search sobre los hiperparámetros de tendencia y estacionales

## Exponential Smoothing (Suavizado Exponencial)

El suavizado exponencial es un método de predicción de series temporales de datos univariados que puede ser extendido para manejar datos con tendencias sistemáticas y componente estacional.

### Concepto Principal

Los métodos de exponential smoothing producen predicciones que son promedios ponderados de observaciones pasadas, donde **los pesos decrecen exponencialmente** a medida que las observaciones se vuelven más antiguas. Es decir, cuanto más reciente es la observación, mayor es el peso asociado.

### Tipos de Exponential Smoothing

Existen tres tipos principales (también conocidos como **modelos ETS** - Error, Trend, Seasonality):

#### 1. Single Exponential Smoothing (SES)

El suavizado exponencial simple **no asume ninguna estructura** en los datos (sin tendencia ni estacionalidad).

- Requiere un único parámetro: **Alpha (α)**, también llamado factor de suavizado
- Alpha controla la tasa a la que la influencia de observaciones en pasos temporales previos decae exponencialmente
- α se establece entre 0 y 1:
  - Valores cercanos a 1: aprendizaje rápido (solo los valores más recientes influencian los forecasts)
  - Valores cercanos a 0: aprendizaje lento (las observaciones pasadas tienen gran influencia)

**Hiperparámetros:**

- *α*: Factor de suavizado para el nivel

#### 2. Double Exponential Smoothing (Holt's Linear Trend)

El suavizado exponencial doble **maneja tendencias** en la serie temporal univariada.

- Añade un factor de suavizado adicional **Beta (β)** para controlar el decaimiento de la influencia del cambio en la tendencia
- Soporta dos tipos de tendencias:
  - **Aditiva**: Tendencia lineal
  - **Multiplicativa**: Tendencia exponencial

**Dampening (Amortiguación):**

Para forecasts de largo alcance (multi-step), la tendencia puede continuar de manera poco realista. El dampening reduce el tamaño de la tendencia en pasos temporales futuros hasta una línea recta (sin tendencia).

- **Phi (φ)**: Coeficiente de amortiguación que controla la tasa de dampening
- Tipos de dampening:
  - **Aditivo**: Amortiguar tendencia linealmente
  - **Multiplicativo**: Amortiguar tendencia exponencialmente

**Hiperparámetros:**

- *α*: Factor de suavizado para el nivel
- *β*: Factor de suavizado para la tendencia
- Tipo de tendencia: Aditiva o multiplicativa
- Tipo de dampening: Aditivo o multiplicativo
- *φ*: Coeficiente de amortiguación

#### 3. Triple Exponential Smoothing (Holt-Winters)

El suavizado exponencial triple **también maneja componente estacional** en la serie temporal univariada.

- También llamado **Holt-Winters Exponential Smoothing**
- Añade el parámetro **Gamma (γ)** que controla la influencia del componente estacional
- La estacionalidad puede modelarse como:
  - **Aditiva**: Estacionalidad lineal
  - **Multiplicativa**: Estacionalidad exponencial
- Es el método más avanzado y puede configurarse para desarrollar modelos de suavizado simple y doble
- Permite que los patrones de nivel, tendencia y estacionalidad cambien con el tiempo (método adaptativo)

**Hiperparámetros:**

- *α*: Factor de suavizado para el nivel
- *β*: Factor de suavizado para la tendencia
- Tipo de tendencia: Aditiva o multiplicativa
- Tipo de dampening: Aditivo o multiplicativo
- *φ*: Coeficiente de amortiguación
- *γ*: Factor de suavizado para la estacionalidad
- Tipo de estacionalidad: Aditiva o multiplicativa
- **Period**: Pasos temporales en el período estacional (ej. Period = 12 para datos mensuales con ciclo anual)

### Configuración de Exponential Smoothing

- Todos los hiperparámetros del modelo pueden especificarse explícitamente
- Es común usar **optimización numérica** para buscar y encontrar los coeficientes de suavizado (α, β, γ, φ) que resulten en el menor error
- Los parámetros que especifican el tipo de cambio en tendencia y estacionalidad (aditivo vs multiplicativo, dampening) deben especificarse explícitamente
- La estimación se realiza minimizando la SSE (suma de errores cuadrados)

## Conclusión

Los métodos clásicos de forecasting (naive, ARIMA/SARIMA y exponential smoothing) son fundamentales porque:

1. Proporcionan baselines sólidos para evaluar modelos más complejos
2. En muchos casos superan a métodos más sofisticados
3. Son más interpretables y requieren menos datos que deep learning
4. Deben ser evaluados antes de explorar métodos más avanzados
