# Proceso de Implementación de Modelos de Predicción de Series Temporales

## Resumen del Proceso

| Paso | Descripción               | Objetivo                                        |
| ---- | ------------------------- | ----------------------------------------------- |
| 1    | Definir el problema       | Comprender los requisitos y características     |
| 2    | Diseñar un set de pruebas | Establecer cómo evaluar los modelos candidatos  |
| 3    | Probar los modelos        | Evaluar múltiples modelos y configuraciones     |
| 4    | Finalizar el modelo       | Preparar el modelo seleccionado para producción |

---

## Paso 1: Definir el Problema

La definición correcta del problema es fundamental para el éxito del proyecto. Se deben responder las siguientes preguntas clave:

### 1.1 Preguntas sobre Inputs y Outputs

1. **¿Cuáles son los inputs y outputs para una predicción?**
   - Identificar las variables de entrada disponibles
   - Definir la variable objetivo a predecir
   - Determinar el horizonte de predicción requerido

2. **¿Cuáles son las variables endógenas y exógenas?**
   - **Variables endógenas**: Variables que se explican dentro del modelo (la serie temporal principal)
   - **Variables exógenas**: Variables externas que pueden influir en la predicción (ej. temperatura, días festivos, indicadores económicos)

### 1.2 Preguntas sobre la Estructura de la Serie Temporal

1. **¿La serie temporal presenta estructura (tendencia, estacionalidad) o es desestructurada?**
   - **Serie estructurada**: Presenta patrones identificables como:
     - **Tendencia**: Movimiento ascendente o descendente a largo plazo
     - **Estacionalidad**: Patrones que se repiten en intervalos regulares (diario, semanal, anual)
     - **Ciclos**: Fluctuaciones de largo plazo no necesariamente regulares
   - **Serie desestructurada**: No presenta patrones claros, comportamiento similar a ruido aleatorio

2. **¿Estás trabajando en un problema de modelado predictivo estructurado o desestructurado?**
   - **Problema estructurado**: La serie tiene componentes predecibles (tendencia + estacionalidad + residuo)
   - **Problema desestructurado**: La serie es principalmente aleatoria, difícil de predecir más allá de modelos simples

### 1.3 Preguntas sobre el Tipo de Serie Temporal

1. **¿Estás trabajando en un problema de series temporales univariado o multivariado?**
   - **Univariado**: Una sola variable a predecir usando solo sus valores históricos
   - **Multivariado**: Múltiples variables interrelacionadas que se predicen simultáneamente

2. **¿Requieres una predicción de un solo paso o de múltiples pasos?**
   - **Un solo paso (one-step)**: Predecir el siguiente valor inmediato
   - **Múltiples pasos (multi-step)**: Predecir varios valores futuros consecutivos
   - Estrategias para multi-step: recursiva, directa, MIMO (Multiple Input Multiple Output)

### 1.4 Preguntas sobre el Modelo

1. **¿Requieres un modelo estático o que se actualice dinámicamente?**
   - **Modelo estático**: Entrenado una vez y usado sin modificaciones
   - **Modelo dinámico**: Se re-entrena periódicamente con nuevos datos (online learning)

2. **¿Tus observaciones son contiguas o no contiguas?**
   - **Contiguas**: Datos sin valores faltantes en la secuencia temporal
   - **No contiguas**: Datos con gaps que requieren imputación o tratamiento especial

### 1.5 Herramientas de Análisis

Para responder estas preguntas nos ayudaremos de:

- **Visualizaciones de datos**: Gráficos de línea, descomposición, autocorrelación (ACF/PACF)
- **Análisis estadísticos**: Tests de estacionariedad (ADF, KPSS), análisis de estacionalidad
- **Expertos del dominio**: Conocimiento específico del negocio o área de aplicación
- **Stakeholders del proyecto**: Requisitos de negocio y restricciones operativas

#### Descomposición de Series Temporales

Una serie temporal estructurada se puede descomponer en:

$$Y_t = T_t + S_t + R_t \quad \text{(modelo aditivo)}$$

$$Y_t = T_t \times S_t \times R_t \quad \text{(modelo multiplicativo)}$$

Donde:

- $T_t$: Componente de tendencia
- $S_t$: Componente estacional
- $R_t$: Residuo o componente aleatorio

---

## Paso 2: Diseñar el Set de Pruebas

### 2.1 Estrategias de División de Datos

| Estrategia                       | Descripción                                        | Cuándo usar                           |
| -------------------------------- | -------------------------------------------------- | ------------------------------------- |
| **Train-Test Split**             | División simple cronológica (ej. 80%-20%)          | Datasets grandes, evaluación rápida   |
| **Walk-Forward Validation**      | Re-entrenamiento progresivo con ventana deslizante | Evaluación robusta, simula producción |
| **Time Series Cross-Validation** | Múltiples divisiones temporales                    | Estimación de varianza del error      |
| **Blocked Cross-Validation**     | Bloques temporales con gaps                        | Evitar data leakage                   |

### 2.2 Métricas de Evaluación

#### Métricas de Escala Dependiente

- **MAE (Mean Absolute Error)**: $\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|$
- **RMSE (Root Mean Square Error)**: $\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}$

#### Métricas de Escala Independiente

- **MAPE (Mean Absolute Percentage Error)**: $\text{MAPE} = \frac{100}{n}\sum_{i=1}^{n}\left|\frac{y_i - \hat{y}_i}{y_i}\right|$
- **sMAPE (Symmetric MAPE)**: Versión simétrica que evita problemas con valores cercanos a cero

#### Métricas Relativas

- **MASE (Mean Absolute Scaled Error)**: Compara el error con un modelo naive estacional
- **Skill Score**: Mejora porcentual sobre un modelo de referencia

### 2.3 Consideraciones Importantes

- **Evitar data leakage**: No usar información futura durante el entrenamiento
- **Respetar la cronología**: Siempre entrenar con datos anteriores a los de prueba
- **Considerar estacionalidad**: El set de prueba debe incluir ciclos completos si existe estacionalidad

---

## Paso 3: Probar los Modelos

Se deben evaluar múltiples modelos para descubrir las **3 a 5 mejores configuraciones** de cada tipo. El proceso debe ser sistemático y progresivo.

### 3.1 Orden Recomendado de Evaluación

```text
Modelos Simples → Estadísticos → ML Lineal → ML No Lineal → Ensemble → Deep Learning
```

### 3.2 Categorías de Modelos

#### 1. Modelos Base (Baseline)

Punto de referencia mínimo que cualquier modelo sofisticado debe superar:

| Modelo             | Descripción                      | Fórmula                                               |
| ------------------ | -------------------------------- | ----------------------------------------------------- |
| **Naive**          | Último valor observado           | $\hat{y}_{t+1} = y_t$                                 |
| **Seasonal Naive** | Valor del mismo período anterior | $\hat{y}_{t+1} = y_{t-s}$                             |
| **Mean**           | Promedio histórico               | $\hat{y}_{t+1} = \bar{y}$                             |
| **Drift**          | Tendencia lineal simple          | $\hat{y}_{t+h} = y_t + h \cdot \frac{y_t - y_1}{t-1}$ |

#### 2. Modelos ARIMA (Box-Jenkins)

Metodología sistemática para series temporales estacionarias:

- **AR (Autoregressive)**: Regresión sobre valores pasados
- **I (Integrated)**: Diferenciación para lograr estacionariedad
- **MA (Moving Average)**: Regresión sobre errores pasados
- **SARIMA**: Extensión con componente estacional $(p,d,q)(P,D,Q)_s$
- **ARIMAX/SARIMAX**: Inclusión de variables exógenas

**Proceso Box-Jenkins:**

1. Identificación del modelo (ACF/PACF)
2. Estimación de parámetros
3. Diagnóstico de residuos
4. Predicción

#### 3. Suavizado Exponencial (ETS)

Familia de modelos que ponderan observaciones pasadas exponencialmente:

| Tipo                      | Componentes                        | Uso                                    |
| ------------------------- | ---------------------------------- | -------------------------------------- |
| **Simple (SES)**          | Nivel                              | Series sin tendencia ni estacionalidad |
| **Doble (Holt)**          | Nivel + Tendencia                  | Series con tendencia                   |
| **Triple (Holt-Winters)** | Nivel + Tendencia + Estacionalidad | Series con estructura completa         |

Variantes:

- Tendencia: Ninguna, Aditiva, Aditiva Amortiguada, Multiplicativa, Multiplicativa Amortiguada
- Estacionalidad: Ninguna, Aditiva, Multiplicativa

#### 4. Machine Learning Lineal

Modelos que asumen relaciones lineales entre features y target:

- **Regresión Lineal**: Baseline de ML
- **Ridge Regression**: Regularización L2 para evitar overfitting
- **Lasso Regression**: Regularización L1 para selección de features
- **Elastic Net**: Combinación de L1 y L2

**Features típicas para series temporales:**

- Lags de la variable objetivo
- Medias móviles
- Variables de calendario (día de semana, mes, etc.)
- Features estacionales (seno/coseno)

#### 5. Machine Learning No Lineal

Modelos que capturan relaciones no lineales:

| Modelo                  | Fortaleza                | Debilidad                  |
| ----------------------- | ------------------------ | -------------------------- |
| **KNN**                 | Simple, sin suposiciones | Sensible a la escala       |
| **Árboles de Decisión** | Interpretable            | Propenso a overfitting     |
| **SVR**                 | Robusto a outliers       | Costoso computacionalmente |
| **XGBoost**             | Alto rendimiento         | Requiere tuning            |

#### 6. Ensemble Machine Learning

Combinación de múltiples modelos para mejorar la predicción:

- **Random Forest**: Bagging de árboles de decisión
- **Gradient Boosting**: XGBoost, LightGBM, CatBoost
- **Stacking**: Meta-modelo que aprende a combinar predicciones base
- **Blending**: Promedio ponderado de predicciones

#### 7. Deep Learning

Redes neuronales para patrones complejos:

| Arquitectura     | Especialidad                     | Aplicación            |
| ---------------- | -------------------------------- | --------------------- |
| **MLP**          | Relaciones no lineales generales | Baseline de DL        |
| **CNN**          | Patrones locales en secuencias   | Detección de patrones |
| **RNN/LSTM/GRU** | Dependencias temporales largas   | Secuencias complejas  |
| **Transformer**  | Atención global                  | Series muy largas     |
| **Híbridos**     | Combinar fortalezas              | CNN-LSTM, ConvLSTM    |

### 3.3 Estrategia de Evaluación

1. **Empezar simple**: Establecer baseline con modelos naive
2. **Progresión gradual**: Aumentar complejidad solo si mejora métricas
3. **Benchmark continuo**: Usar el mejor modelo actual como referencia
4. **Documentar resultados**: Registrar configuraciones y métricas de cada experimento

```python
# Ejemplo de estructura de registro
resultados = {
    'modelo': 'SARIMA(1,1,1)(1,1,1,12)',
    'MAE': 15.3,
    'RMSE': 22.1,
    'MAPE': 4.2,
    'tiempo_entrenamiento': '2.3s',
    'hiperparámetros': {...}
}
```

---

## Paso 4: Finalizar el Modelo

### 4.1 Selección del Modelo Final

Criterios para la selección:

| Criterio              | Descripción                          | Peso  |
| --------------------- | ------------------------------------ | ----- |
| **Precisión**         | Mejor métrica de error               | Alto  |
| **Robustez**          | Consistencia en diferentes períodos  | Alto  |
| **Interpretabilidad** | Facilidad para explicar predicciones | Medio |
| **Velocidad**         | Tiempo de entrenamiento e inferencia | Medio |
| **Mantenibilidad**    | Facilidad de actualización           | Bajo  |

### 4.2 Preparación para Producción

1. **Re-entrenamiento final**: Usar todos los datos disponibles
2. **Validación de sanidad**: Verificar predicciones con expertos del dominio
3. **Documentación**: Registrar arquitectura, hiperparámetros y limitaciones

### 4.3 Persistencia del Modelo

```python
# Opciones de serialización
import joblib
import pickle

# Para modelos scikit-learn / statsmodels
joblib.dump(modelo, 'modelo_final.joblib')

# Para modelos deep learning (TensorFlow/Keras)
modelo.save('modelo_final.h5')  # o SavedModel

# Para modelos PyTorch
torch.save(modelo.state_dict(), 'modelo_final.pth')
```

### 4.4 Integración en Producción

Consideraciones para el despliegue:

- **API REST**: Exponer el modelo como servicio web
- **Batch Processing**: Predicciones programadas en lotes
- **Streaming**: Predicciones en tiempo real
- **Monitoreo**: Detectar drift y degradación del modelo

### 4.5 Mantenimiento Continuo

```text
┌─────────────────────────────────────────────────────────────┐
│                    CICLO DE VIDA DEL MODELO                 │
├─────────────────────────────────────────────────────────────┤
│  Despliegue → Monitoreo → Detección de Drift → Re-training │
│       ↑                                              │      │
│       └──────────────────────────────────────────────┘      │
└─────────────────────────────────────────────────────────────┘
```

---

## Referencias y Recursos Adicionales

### Libros Recomendados

- *Forecasting: Principles and Practice* (Hyndman & Athanasopoulos) - [otexts.com/fpp3](https://otexts.com/fpp3)
- *Time Series Analysis and Its Applications* (Shumway & Stoffer)
- *Deep Learning for Time Series Forecasting* (Brownlee)

### Bibliotecas Útiles

| Biblioteca            | Lenguaje | Especialidad                     |
| --------------------- | -------- | -------------------------------- |
| `statsmodels`         | Python   | ARIMA, ETS, tests estadísticos   |
| `prophet`             | Python/R | Series con estacionalidad fuerte |
| `sktime`              | Python   | ML para series temporales        |
| `darts`               | Python   | Framework unificado              |
| `tslearn`             | Python   | Clustering y clasificación       |
| `pytorch-forecasting` | Python   | Deep learning para forecasting   |

---

Documento actualizado: Enero 2025
