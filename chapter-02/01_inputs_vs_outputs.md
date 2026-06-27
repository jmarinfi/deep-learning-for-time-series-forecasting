# Plan de Acción Robusto: Predicción de Series Temporales para Criptomonedas con Deep Learning

---

## 🎯 1. Resumen Ejecutivo

### 1.1 Objetivos del Proyecto

| Objetivo                    | Descripción                                    | KPI                                          |
| --------------------------- | ---------------------------------------------- | -------------------------------------------- |
| **Predicción de Precios**   | Forecasting de precio de cierre para 1-30 días | MAPE < 5% (corto plazo), < 15% (medio plazo) |
| **Predicción de Dirección** | Clasificación binaria/ternaria de movimiento   | Accuracy > 60%, F1-Score > 0.65              |
| **Gestión de Volatilidad**  | Estimación de intervalos de confianza          | Coverage 90-95%                              |
| **Sistema Robusto**         | Estabilidad en diferentes regímenes de mercado | Degradación < 200% entre regímenes           |

### 1.2 Principios Fundamentales

```text
1. DETERMINACIÓN EMPÍRICA: Todos los hiperparámetros validados experimentalmente
2. NO DATA LEAKAGE: Validación temporal estricta, sin solapamiento en test
3. WALK-FORWARD VALIDATION: Mínimo 100 splits temporales
4. ESTABILIDAD > PRECISIÓN: Priorizar modelos consistentes sobre picos de rendimiento
5. INTERPRETABILIDAD: Entender qué variables impulsan las predicciones
6. BACKTESTING REALISTA: Simular condiciones de trading real (spreads, slippage)
7. GESTIÓN DE REGÍMENES: Validar en alcista, bajista, lateral y crisis
8. PARSIMONIA: Preferir modelos simples que generalicen bien
9. MONITOREO CONTINUO: Detectar drift y degradación del modelo
10. DOCUMENTACIÓN RIGUROSA: Reproducibilidad total de experimentos
```

---

## 🔬 2. Fase de Exploración y Preparación de Datos (Semanas 1-2)

### 2.1 Recopilación de Datos

#### 2.1.1 Datos de Mercado (OHLCV)

```python
# Fuentes recomendadas para datos históricos
sources = {
    'exchanges': [
        'Binance API',  # Más líquido, datos desde 2017
        'Coinbase Pro',  # Regulado, datos confiables
        'Kraken',        # Histórico extenso
    ],
    'agregadores': [
        'CryptoCompare',  # Agregación multi-exchange
        'CoinGecko API',  # Gratuito, buena cobertura
        'Messari OnChainFX',  # Datos on-chain + mercado
    ],
    'frecuencias': {
        'intraday': '1h, 4h',  # Para predicción corto plazo
        'daily': '1d',          # Para medio plazo
        'weekly': '1w',         # Para análisis de tendencia
    }
}
```

**Criterios de Calidad**:

- [ ] Mínimo 3 años de historia (incluir ciclos alcistas/bajistas)
- [ ] Sin gaps > 5% de observaciones consecutivas
- [ ] Validación de precios extremos (detectar flash crashes)
- [ ] Consistencia entre fuentes (correlación > 0.99)

#### 2.1.2 Variables Endógenas - Core Set

```python
import pandas as pd
import ta  # Technical Analysis library

def create_core_features(df):
    """
    Variables endógenas obligatorias - validadas empíricamente
    """
    features = df.copy()

    # 1. PRECIO Y RETORNOS
    features['returns'] = df['close'].pct_change()
    features['log_returns'] = np.log(df['close'] / df['close'].shift(1))
    features['price_change'] = df['close'] - df['open']

    # 2. VOLATILIDAD
    features['volatility_7d'] = features['returns'].rolling(7).std()
    features['volatility_30d'] = features['returns'].rolling(30).std()
    features['atr_14'] = ta.volatility.AverageTrueRange(
        df['high'], df['low'], df['close'], window=14
    ).average_true_range()

    # 3. VOLUMEN
    features['volume_change'] = df['volume'].pct_change()
    features['volume_sma_ratio'] = df['volume'] / df['volume'].rolling(20).mean()
    features['price_volume_trend'] = ta.volume.VolumePriceTrendIndicator(
        df['close'], df['volume']
    ).volume_price_trend()

    # 4. INDICADORES TÉCNICOS (Top-5 por evidencia empírica)
    features['rsi_14'] = ta.momentum.RSIIndicator(df['close'], window=14).rsi()
    features['macd'] = ta.trend.MACD(df['close']).macd()
    features['bb_width'] = ta.volatility.BollingerBands(df['close']).bollinger_wband()
    features['sma_20'] = ta.trend.SMAIndicator(df['close'], window=20).sma_indicator()
    features['sma_50'] = ta.trend.SMAIndicator(df['close'], window=50).sma_indicator()

    return features
```

#### 2.1.3 Variables Exógenas - Priorización

| Categoría                     | Variables                                                 | Fuente                     | Complejidad | Evidencia Predictiva |
| ----------------------------- | --------------------------------------------------------- | -------------------------- | ----------- | -------------------- |
| **On-Chain (Alta Prioridad)** | Hash rate, active addresses, transaction count, NVT ratio | Glassnode, CryptoQuant     | Media       | ⭐⭐⭐⭐⭐           |
| **Cross-Crypto**              | Correlación con BTC, dominancia BTC, spread BTC-ETH       | CoinGecko API              | Baja        | ⭐⭐⭐⭐             |
| **Sentimiento**               | Fear & Greed Index, social volume, weighted sentiment     | Alternative.me, LunarCrush | Media       | ⭐⭐⭐               |
| **DeFi Metrics**              | TVL, DEX volume, stablecoin supply                        | DefiLlama, Dune Analytics  | Media       | ⭐⭐⭐               |
| **Macro (Baja Prioridad)**    | VIX, DXY, Gold, S&P500                                    | Yahoo Finance              | Baja        | ⭐⭐                 |

**Protocolo de Inclusión de Exógenas**:

1. Calcular correlación cruzada con lags de 0-7 días
2. Test de Granger Causality (p-value < 0.05)
3. Entrenar modelo con/sin variable
4. Incluir solo si ΔRMSE > 2% en ≥ 60% de splits

### 2.2 Análisis Exploratorio (EDA)

```markdown
## Checklist EDA Obligatorio

- [ ] Visualización de serie temporal completa + zoom en subperiodos
- [ ] Detección de outliers (Z-score > 3 o IQR method)
- [ ] Test de estacionariedad (ADF, KPSS)
- [ ] Análisis de autocorrelación (ACF/PACF)
- [ ] Estacionalidad (descomposición STL)
- [ ] Distribución de retornos (test normalidad, kurtosis)
- [ ] Correlación entre variables (heatmap)
- [ ] Análisis de regímenes de mercado (HMM o K-means)
- [ ] Identificación de eventos extremos (crashes, pumps)
- [ ] Análisis de volumen vs movimiento de precio
- [ ] Comparación entre criptomonedas
- [ ] Análisis de spreads entre exchanges
- [ ] Patterns visualization (support/resistance)
- [ ] Volume profile analysis
- [ ] Documentar hallazgos en notebook ejecutable
```

---

## 🔍 3. Fase de Determinación de Ventanas Temporales (Semanas 3-4)

### 3.1 Metodología para Lookback Window (Input)

#### 3.1.1 Fundamentación Teórica

**Relación U-Shaped**: El error predictivo sigue una curva en U según la longitud del lookback:

```text
Lookback muy corto (< 14 días):
  ❌ Información insuficiente para capturar patrones
  ❌ Ruido domina señal

Lookback óptimo (30-90 días para crypto):
  ✅ Captura ciclos de volatilidad
  ✅ Balance señal-ruido óptimo

Lookback muy largo (> 180 días):
  ❌ Información obsoleta (regímenes antiguos)
  ❌ Overfitting a patrones no relevantes
```

#### 3.1.2 Grid Search Sistemático

```python
from sklearn.model_selection import TimeSeriesSplit

def optimize_lookback_window(data, target_col='close', horizons=[7, 14, 30]):
    """
    Búsqueda sistemática del lookback óptimo
    """

    # 1. DEFINIR ESPACIO DE BÚSQUEDA
    lookback_candidates = {
        'hourly_data': [24, 48, 72, 168, 336],  # 1d, 2d, 3d, 1w, 2w
        'daily_data': [14, 30, 45, 60, 90, 120]  # 2w-4m
    }

    data_freq = infer_frequency(data)
    candidates = lookback_candidates[data_freq]

    results = []

    for horizon in horizons:
        print(f"\n{'='*60}")
        print(f"Evaluating for Horizon = {horizon} periods")
        print(f"{'='*60}")

        for lookback in candidates:
            # 2. WALK-FORWARD VALIDATION (100 splits)
            tscv = TimeSeriesSplit(n_splits=100)
            errors = []

            for train_idx, test_idx in tscv.split(data):
                # Asegurar no solapamiento
                train_end = train_idx[-1]
                test_start = test_end + 1
                test_end = min(test_start + horizon, len(data))

                # Extraer ventana de entrenamiento
                train_window = data.iloc[train_end-lookback:train_end]
                test_window = data.iloc[test_start:test_end]

                # Entrenar modelo simple (baseline LSTM)
                model = create_baseline_lstm(lookback, horizon)
                model.fit(train_window)

                # Predecir
                pred = model.predict(horizon)
                actual = test_window[target_col].values

                # Calcular error
                rmse = np.sqrt(mean_squared_error(actual, pred))
                mape = mean_absolute_percentage_error(actual, pred)

                errors.append({'rmse': rmse, 'mape': mape})

            # 3. CALCULAR SCORE CON PENALIZACIÓN DE VARIANZA
            mean_rmse = np.mean([e['rmse'] for e in errors])
            std_rmse = np.std([e['rmse'] for e in errors])
            score = mean_rmse + 0.5 * std_rmse  # λ = 0.5

            results.append({
                'lookback': lookback,
                'horizon': horizon,
                'mean_rmse': mean_rmse,
                'std_rmse': std_rmse,
                'score': score,
                'mean_mape': np.mean([e['mape'] for e in errors])
            })

    # 4. SELECCIONAR ÓPTIMO POR HORIZONTE
    df_results = pd.DataFrame(results)
    optimal_configs = df_results.loc[df_results.groupby('horizon')['score'].idxmin()]

    return optimal_configs, df_results
```

**Ratio Lookback/Horizon Esperado**: 4x-6x (ej: horizon 7d → lookback 30-45d)

### 3.2 Metodología para Prediction Horizon (Output)

#### 3.2.1 Análisis de Degradación

```python
def analyze_prediction_degradation(model, data, lookback_optimal):
    """
    Medir degradación del error según horizonte de predicción
    """
    horizons = [1, 3, 7, 14, 21, 30, 60]  # días
    metrics = []

    for h in horizons:
        errors = []

        # 50 splits para cada horizonte
        for i in range(50):
            train_end = len(data) - 60 + i
            train = data[train_end-lookback_optimal:train_end]
            test = data[train_end:train_end+h]

            model.fit(train)
            pred = model.predict(h)
            actual = test['close'].values

            mape = mean_absolute_percentage_error(actual, pred)
            errors.append(mape)

        metrics.append({
            'horizon': h,
            'mean_mape': np.mean(errors),
            'std_mape': np.std(errors)
        })

    df_metrics = pd.DataFrame(metrics)

    # Calcular tasa de degradación
    mape_7d = df_metrics[df_metrics['horizon'] == 7]['mean_mape'].values[0]
    mape_30d = df_metrics[df_metrics['horizon'] == 30]['mean_mape'].values[0]
    degradation_rate = (mape_30d - mape_7d) / mape_7d * 100

    return df_metrics, degradation_rate
```

#### 3.2.2 Criterios de Aceptación

| Horizonte    | MAPE Máximo | Degradación Máxima | Uso Recomendado       |
| ------------ | ----------- | ------------------ | --------------------- |
| **1-3 días** | < 3%        | N/A (baseline)     | Day trading, scalping |
| **7 días**   | < 5%        | < 100% vs 1d       | Swing trading         |
| **14 días**  | < 10%       | < 150% vs 7d       | Position trading      |
| **30 días**  | < 15%       | < 200% vs 7d       | Medio plazo           |

**Regla de Oro**: Si degradación excede 200%, REDUCIR horizonte o AUMENTAR complejidad del modelo.

---

## 🎯 4. Fase de Selección y Evaluación de Variables (Semanas 5-6)

### 4.1 Pipeline de Feature Selection

```markdown
## Pipeline de 5 Etapas para Feature Selection

### Etapa 1: Filtrado Estadístico Inicial (Rápido)

- Correlación de Pearson con target (umbral: |r| > 0.05)
- Correlación de Spearman (relaciones no-lineales)
- Eliminar variables con varianza < 0.01

### Etapa 2: Análisis de Causalidad Temporal

- Granger Causality Test (p-value < 0.05)
- Cross-Correlation con lags 0-7 días
- Transfer Entropy (opcional, computacionalmente intensivo)

### Etapa 3: Mutual Information (ML-free)

- Mutual Information Score (umbral > 0.10 bits)
- Ventaja: Captura relaciones no-lineales sin entrenar modelo
- Normalizar por entropía del target

### Etapa 4: Model-Based Importance (SHAP + Permutation)

- Entrenar LightGBM interpretable en 30 splits temporales
- Calcular SHAP values: mean(|SHAP|) por variable
- Permutation Importance: ΔRMSE al permutar variable
- Consenso: Mantener si ambos métodos coinciden en top-20

### Etapa 5: Variable Selection Network (VSN) - Avanzado

- Implementar Temporal Fusion Transformer con VSN
- Extraer pesos de atención por variable
- Identificar variables con importancia dinámica (cambia según régimen)

## Criterio Final de Selección:

✅ Pasar Etapa 1 Y 2
✅ (Mutual Information > 0.10) O (SHAP en top-15) O (Permutation Importance > 2% ΔRMSE)
✅ No multicolinealidad severa (VIF < 10)
```

### 4.2 Implementación de SHAP Analysis

```python
import shap
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit

def compute_feature_importance_shap(X, y, n_splits=30):
    """
    Feature importance robusta con SHAP values
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    all_shap_values = []

    for train_idx, val_idx in tscv.split(X):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        # Entrenar modelo interpretable
        model = lgb.LGBMRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.05,
            random_state=42
        )
        model.fit(X_train, y_train)

        # Calcular SHAP values
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_val)
        all_shap_values.append(np.abs(shap_values).mean(axis=0))

    # Agregar SHAP values de todos los splits
    mean_shap = np.mean(all_shap_values, axis=0)
    std_shap = np.std(all_shap_values, axis=0)

    importance_df = pd.DataFrame({
        'feature': X.columns,
        'mean_shap': mean_shap,
        'std_shap': std_shap,
        'cv_stability': std_shap / (mean_shap + 1e-8)  # Menor es mejor
    }).sort_values('mean_shap', ascending=False)

    # Criterio: Top-k que explican 90% de varianza SHAP
    cumsum = importance_df['mean_shap'].cumsum() / importance_df['mean_shap'].sum()
    top_features = importance_df[cumsum <= 0.90]['feature'].tolist()

    return importance_df, top_features
```

### 4.3 Evaluación de Variables Exógenas

**Protocolo Incremental**:

```python
def evaluate_exogenous_variables(base_features, exog_candidates, target):
    """
    Evaluación incremental de variables exógenas
    """
    results = []

    # Baseline: solo variables endógenas
    baseline_score = train_evaluate_model(base_features, target)

    for exog_var in exog_candidates:
        # Añadir variable exógena
        features_with_exog = pd.concat([base_features, exog_var], axis=1)

        # Evaluar en 50 splits
        scores = []
        for split in range(50):
            score = train_evaluate_model(features_with_exog, target, split)
            scores.append(score)

        improvement = (baseline_score - np.mean(scores)) / baseline_score * 100
        consistency = sum(s < baseline_score for s in scores) / len(scores)

        results.append({
            'variable': exog_var.name,
            'improvement': improvement,
            'consistency': consistency,
            'include': improvement > 2.0 and consistency > 0.6
        })

    return pd.DataFrame(results).sort_values('improvement', ascending=False)
```

---

## 📊 5. Fase de Modelado y Arquitectura (Semanas 7-9)

### 5.1 Progresión de Modelos (Baseline → Advanced)

```markdown
## Estrategia de Modelado Incremental

### Nivel 1: Modelos Baseline (Semana 7)

Propósito: Establecer benchmarks y validar pipeline

1. **Naive Forecasting**
   - Último valor conocido (persistence)
   - Media móvil simple
   - ARIMA(p,d,q) optimizado
2. **LSTM Básico**
   - 2 capas LSTM (64, 32 units)
   - Dropout 0.2
   - Dense output layer

Expected Performance: MAPE 8-12% (7d horizon)

### Nivel 2: Modelos Intermedios (Semana 8)

Propósito: Incorporar features engineering y atención

1. **GRU + Attention**
   - 3 capas GRU (128, 64, 32)
   - Self-attention mechanism
   - Residual connections
2. **CNN-LSTM Hybrid**
   - 1D CNN para extracción de patrones locales
   - LSTM para dependencias temporales
   - Multi-task learning (precio + dirección)

Expected Performance: MAPE 5-8% (7d horizon)

### Nivel 3: Modelos Avanzados (Semana 9)

Propósito: State-of-the-art interpretable forecasting

1. **Temporal Fusion Transformer (TFT)** ⭐ RECOMENDADO
   - Variable Selection Network (VSN)
   - Multi-head attention
   - Quantile outputs (intervalos de confianza)
   - Interpretabilidad built-in
2. **N-BEATS (Neural Basis Expansion)**
   - Arquitectura interpretable por diseño
   - Descomposición trend + seasonality
   - Ensemble de múltiples stacks

Expected Performance: MAPE 3-6% (7d horizon)

## Criterio de Selección Final:

✅ Performance (60%): MAPE, RMSE, Sharpe Ratio en backtesting
✅ Interpretabilidad (20%): SHAP, attention weights, feature importance
✅ Robustez (20%): Estabilidad en diferentes regímenes, degradación controlada
```

### 5.2 Implementación de Temporal Fusion Transformer

```python
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.metrics import QuantileLoss
import pytorch_lightning as pl

def create_tft_model(data, config):
    """
    Implementación de TFT con mejores prácticas para crypto
    """

    # 1. PREPARAR DATASET
    max_encoder_length = config['lookback']
    max_prediction_length = config['horizon']

    training = TimeSeriesDataSet(
        data[lambda x: x.time_idx <= config['train_end']],
        time_idx="time_idx",
        target="close",
        group_ids=["crypto_id"],  # Para multi-crypto

        # Variables estáticas (no cambian en el tiempo)
        static_categoricals=["crypto_id"],

        # Variables conocidas en el futuro
        time_varying_known_reals=["time_idx", "hour", "day_of_week"],

        # Variables desconocidas (a predecir)
        time_varying_unknown_reals=[
            "close", "volume", "returns", "volatility_7d",
            "rsi_14", "macd", "bb_width"  # Top features del análisis SHAP
        ],

        max_encoder_length=max_encoder_length,
        max_prediction_length=max_prediction_length,

        # Usar múltiples quantiles para incertidumbre
        target_normalizer=TorchNormalizer(method="standard"),
        add_relative_time_idx=True,
        add_encoder_length=True,
    )

    # 2. CONFIGURAR MODELO TFT
    tft = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=0.001,
        hidden_size=64,  # Reducir si overfitting
        attention_head_size=4,
        dropout=0.1,
        hidden_continuous_size=32,

        # Variable Selection Network
        variable_selection=True,  # ⭐ Clave para interpretabilidad

        # Loss function con quantiles
        loss=QuantileLoss(quantiles=[0.1, 0.5, 0.9]),  # P10, Median, P90

        # Regularización
        reduce_on_plateau_patience=4,
    )

    # 3. ENTRENAR CON EARLY STOPPING
    trainer = pl.Trainer(
        max_epochs=50,
        gpus=1 if torch.cuda.is_available() else 0,
        gradient_clip_val=0.1,
        callbacks=[
            pl.callbacks.EarlyStopping(monitor="val_loss", patience=5),
            pl.callbacks.ModelCheckpoint(monitor="val_loss")
        ]
    )

    trainer.fit(tft, train_dataloaders=training_dataloader, val_dataloaders=val_dataloader)

    return tft, trainer
```

### 5.3 Configuración de Hiperparámetros

```yaml
# Configuración óptima basada en estudios empíricos en crypto

lstm_config:
  architecture:
    layers: [128, 64, 32]
    dropout: 0.2
    recurrent_dropout: 0.1
  optimization:
    learning_rate: 0.001
    optimizer: "adam"
    batch_size: 64
    epochs: 100
    early_stopping_patience: 10

tft_config:
  architecture:
    hidden_size: 64
    attention_heads: 4
    hidden_continuous_size: 32
    dropout: 0.1
  variable_selection:
    enabled: true
    threshold: 0.05
  quantiles: [0.1, 0.25, 0.5, 0.75, 0.9]

training:
  lookback: 60 # días (será optimizado empíricamente)
  horizon: 7 # días (será optimizado empíricamente)
  validation_split: 0.15
  test_split: 0.15
  walk_forward_splits: 100

regularization:
  l2_penalty: 0.001
  gradient_clip: 0.1
  batch_normalization: true
```

---

## ✅ 6. Fase de Validación y Backtesting (Semanas 10-11)

### 6.1 Protocolo de Validación Temporal Estricta

```python
class WalkForwardValidator:
    """
    Validación walk-forward sin data leakage
    """

    def __init__(self, data, lookback, horizon, n_splits=100):
        self.data = data
        self.lookback = lookback
        self.horizon = horizon
        self.n_splits = n_splits
        self.stride = horizon  # ⭐ CRÍTICO: stride = horizon (no solapamiento)

    def split(self):
        """
        Generar splits temporales sin solapamiento
        """
        total_length = len(self.data)
        min_train_size = self.lookback + 252  # Mínimo 1 año de datos

        splits = []

        for i in range(self.n_splits):
            # Calcular índices
            test_end = total_length - (self.n_splits - i - 1) * self.stride
            test_start = test_end - self.horizon
            train_end = test_start
            train_start = max(0, train_end - self.lookback - 252)

            # Validar que hay suficientes datos
            if train_end - train_start < min_train_size:
                break

            splits.append({
                'train_start': train_start,
                'train_end': train_end,
                'test_start': test_start,
                'test_end': test_end,
                'train_data': self.data[train_start:train_end],
                'test_data': self.data[test_start:test_end]
            })

        return splits

    def evaluate(self, model_class, config):
        """
        Evaluar modelo en todos los splits
        """
        splits = self.split()
        results = []

        for i, split in enumerate(splits):
            print(f"Split {i+1}/{len(splits)}")

            # Entrenar modelo
            model = model_class(config)
            model.fit(split['train_data'])

            # Predecir
            predictions = model.predict(self.horizon)
            actuals = split['test_data']['close'].values

            # Métricas
            metrics = self.calculate_metrics(predictions, actuals)
            metrics['split_id'] = i
            metrics['test_period'] = split['test_data'].index[0]

            results.append(metrics)

        return pd.DataFrame(results)

    @staticmethod
    def calculate_metrics(pred, actual):
        return {
            'rmse': np.sqrt(mean_squared_error(actual, pred)),
            'mae': mean_absolute_error(actual, pred),
            'mape': mean_absolute_percentage_error(actual, pred),
            'r2': r2_score(actual, pred),
            'directional_accuracy': np.mean(np.sign(np.diff(pred)) == np.sign(np.diff(actual)))
        }
```

### 6.2 Backtesting con Simulación de Trading

```python
class CryptoBacktester:
    """
    Backtesting realista con costes de transacción
    """

    def __init__(self, initial_capital=10000, transaction_cost=0.001, slippage=0.0005):
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost  # 0.1% fee
        self.slippage = slippage  # 0.05% slippage

    def run_backtest(self, predictions, actual_prices, strategy='long_short'):
        """
        Ejecutar backtesting con estrategia de trading
        """
        capital = self.initial_capital
        positions = []
        trades = []
        portfolio_value = [capital]

        for t in range(1, len(predictions)):
            pred_return = (predictions[t] - actual_prices[t-1]) / actual_prices[t-1]
            actual_return = (actual_prices[t] - actual_prices[t-1]) / actual_prices[t-1]

            # Generar señal
            if strategy == 'long_only':
                signal = 1 if pred_return > 0.01 else 0  # Long si predicción > 1%
            elif strategy == 'long_short':
                signal = np.sign(pred_return)  # 1 (long), -1 (short), 0 (neutral)

            # Ejecutar trade con costes
            if signal != 0:
                effective_return = actual_return * signal

                # Aplicar costes
                effective_return -= (self.transaction_cost + self.slippage)

                # Actualizar capital (100% de capital en cada trade)
                capital *= (1 + effective_return)

                trades.append({
                    'timestamp': t,
                    'signal': signal,
                    'pred_return': pred_return,
                    'actual_return': actual_return,
                    'effective_return': effective_return,
                    'capital': capital
                })

            portfolio_value.append(capital)

        # Calcular métricas de trading
        returns = pd.Series(portfolio_value).pct_change().dropna()

        metrics = {
            'total_return': (capital - self.initial_capital) / self.initial_capital,
            'sharpe_ratio': returns.mean() / returns.std() * np.sqrt(252),  # Anualizado
            'max_drawdown': self.calculate_max_drawdown(portfolio_value),
            'win_rate': sum(1 for t in trades if t['effective_return'] > 0) / len(trades),
            'n_trades': len(trades),
            'avg_trade_return': np.mean([t['effective_return'] for t in trades])
        }

        return metrics, trades, portfolio_value

    @staticmethod
    def calculate_max_drawdown(portfolio_value):
        """
        Calcular máximo drawdown
        """
        cummax = pd.Series(portfolio_value).cummax()
        drawdown = (pd.Series(portfolio_value) - cummax) / cummax
        return drawdown.min()
```

### 6.3 Análisis de Robustez por Regímenes

```python
def analyze_performance_by_regime(results_df, data):
    """
    Evaluar estabilidad del modelo en diferentes regímenes de mercado
    """

    # Identificar regímenes
    data['returns_30d'] = data['close'].pct_change(30)
    data['volatility_30d'] = data['close'].pct_change().rolling(30).std()

    # Clasificar regímenes
    def classify_regime(row):
        if row['returns_30d'] > 0.15:
            return 'bull'  # Alcista
        elif row['returns_30d'] < -0.15:
            return 'bear'  # Bajista
        elif row['volatility_30d'] > data['volatility_30d'].quantile(0.75):
            return 'volatile'  # Alta volatilidad
        else:
            return 'sideways'  # Lateral

    data['regime'] = data.apply(classify_regime, axis=1)

    # Mapear splits a regímenes
    results_df['regime'] = results_df['test_period'].map(
        data.set_index(data.index)['regime']
    )

    # Calcular estadísticas por régimen
    regime_stats = results_df.groupby('regime').agg({
        'mape': ['mean', 'std', 'min', 'max'],
        'sharpe_ratio': ['mean', 'std'],
        'total_return': ['mean', 'std']
    })

    # Test de estabilidad
    mape_variance_across_regimes = regime_stats['mape']['std'].std()

    is_stable = mape_variance_across_regimes < 0.03  # < 3% de std entre regímenes

    return regime_stats, is_stable
```

### 6.4 Criterios de Aprobación del Modelo

```markdown
## Checklist de Aprobación del Modelo

### Criterios de Performance (Obligatorios)

- [ ] **MAPE Medio** < 5% (horizon 7d) o < 15% (horizon 30d)
- [ ] **Directional Accuracy** > 60% consistentemente
- [ ] **Sharpe Ratio** > 1.0 en backtesting (post-costes)
- [ ] **Max Drawdown** < 25% en backtesting
- [ ] **Win Rate** > 55% en estrategia long-short

### Criterios de Robustez (Obligatorios)

- [ ] **Estabilidad entre Regímenes**: std(MAPE) < 3% entre bull/bear/sideways
- [ ] **Degradación Controlada**: Degradation rate < 200% de 7d a 30d
- [ ] **Consistencia Temporal**: MAPE en últimos 20 splits ≤ MAPE medio + 1.5\*std
- [ ] **Sin Overfitting**: Train MAPE ≤ Test MAPE \* 0.9

### Criterios de Interpretabilidad (Recomendados)

- [ ] **Top-5 Variables** explican > 70% de importancia SHAP
- [ ] **Variable Selection** coherente con teoría económica
- [ ] **Attention Weights** interpretables (patrones razonables)
- [ ] **Intervalos de Confianza** calibrados (95% coverage ≈ 95%)

### Criterios de Producción (Obligatorios antes de Deploy)

- [ ] **Latencia de Inferencia** < 1 segundo
- [ ] **Tamaño de Modelo** < 500 MB
- [ ] **Reproducibilidad**: 100% reproducible con random seed
- [ ] **Monitoreo**: Sistema de detección de drift implementado
```

---

## 🚀 7. Fase de Producción y Monitoreo (Semana 12+)

### 7.1 Pipeline de Producción

```python
import mlflow
from prefect import flow, task
import great_expectations as ge

@task
def fetch_latest_data(crypto_id, lookback_days):
    """
    Obtener datos más recientes
    """
    # Implementar lógica de API call
    pass

@task
def validate_data_quality(data):
    """
    Validación de calidad con Great Expectations
    """
    ge_df = ge.from_pandas(data)

    # Expectativas
    ge_df.expect_column_values_to_not_be_null('close')
    ge_df.expect_column_values_to_be_between('close', min_value=0)
    ge_df.expect_column_values_to_not_contain_missing_values('volume')

    validation_result = ge_df.validate()

    if not validation_result['success']:
        raise ValueError("Data quality checks failed")

    return data

@task
def preprocess_features(data):
    """
    Feature engineering
    """
    # Aplicar transformaciones
    pass

@task
def load_model(model_path):
    """
    Cargar modelo desde MLflow registry
    """
    model = mlflow.pytorch.load_model(model_path)
    return model

@task
def predict(model, features):
    """
    Generar predicción
    """
    prediction = model.predict(features)
    return prediction

@task
def monitor_drift(new_data, reference_data):
    """
    Detectar data drift
    """
    from evidently.metric_preset import DataDriftPreset
    from evidently.report import Report

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference_data, current_data=new_data)

    drift_detected = report.as_dict()['metrics'][0]['result']['dataset_drift']

    return drift_detected

@flow
def prediction_pipeline(crypto_id='BTC'):
    """
    Pipeline completo de predicción
    """
    # 1. Obtener datos
    data = fetch_latest_data(crypto_id, lookback_days=60)

    # 2. Validar calidad
    data = validate_data_quality(data)

    # 3. Feature engineering
    features = preprocess_features(data)

    # 4. Cargar modelo
    model = load_model(f"models://crypto-forecaster-{crypto_id}/production")

    # 5. Predicción
    prediction = predict(model, features)

    # 6. Monitoreo de drift
    drift_detected = monitor_drift(features, reference_data)

    if drift_detected:
        # Trigger retraining
        trigger_retraining_pipeline()

    # 7. Guardar predicción
    save_prediction(prediction, crypto_id)

    return prediction
```

### 7.2 Sistema de Monitoreo Continuo

```markdown
## KPIs a Monitorear en Producción

### Métricas de Performance (Actualización Diaria)

1. **Prediction Error Tracking**
   - MAPE rolling 7 días
   - RMSE rolling 30 días
   - Directional accuracy rolling 14 días
2. **Trading Performance** (si aplica)
   - Sharpe ratio rolling 30 días
   - Drawdown actual vs histórico
   - Win rate semanal

### Métricas de Data Quality (Actualización Horaria)

3. **Data Drift Detection**
   - Distribución de features vs referencia
   - Kolmogorov-Smirnov test por variable
   - Population Stability Index (PSI)
4. **Concept Drift**
   - Error trend (¿aumenta con el tiempo?)
   - Cambio en correlaciones

### Alertas Automáticas

⚠️ **Reentrenamiento Necesario** si:

- MAPE actual > MAPE histórico + 2\*std por 7 días consecutivos
- Data drift detectado en > 30% de variables
- Sharpe ratio < 0.5 por 14 días
```

---

## 📋 8. Plan de Ejecución Consolidado (12 Semanas)

### Resumen Ejecutivo por Semanas

| Semana    | Fase                     | Entregables Clave                          | Criterio de Éxito                             |
| --------- | ------------------------ | ------------------------------------------ | --------------------------------------------- |
| **1-2**   | Preparación de Datos     | Dataset OHLCV + on-chain, EDA completo     | Datos limpios, correlaciones documentadas     |
| **3-4**   | Optimización Ventanas    | Lookback y horizon óptimos                 | Grid search completado, degradación analizada |
| **5-6**   | Feature Selection        | Top-15 variables finales                   | SHAP + Granger + MI convergentes              |
| **7**     | Baseline Models          | LSTM/GRU funcionando                       | MAPE < 12% (7d horizon)                       |
| **8**     | Modelos Intermedios      | CNN-LSTM + Attention                       | MAPE < 8% (7d horizon)                        |
| **9**     | Modelos Avanzados        | TFT entrenado                              | MAPE < 6% (7d horizon)                        |
| **10-11** | Validación & Backtesting | 100 splits evaluados, backtesting completo | Todos los criterios de aprobación cumplidos   |
| **12**    | Productivización         | Pipeline en Prefect, monitoreo activo      | Predicciones en producción, dashboards live   |

### Recursos Necesarios

```markdown
## Stack Tecnológico Recomendado

### Datos

- **Mercado**: Binance API, CryptoCompare
- **On-chain**: Glassnode, CryptoQuant (requiere suscripción)
- **Sentimiento**: Alternative.me (Fear & Greed Index), LunarCrush

### Modelado

- **Deep Learning**: PyTorch, PyTorch Forecasting
- **Time Series**: Darts, sktime, statsmodels
- **Feature Engineering**: TA-Lib, pandas-ta
- **Interpretabilidad**: SHAP, Captum

### MLOps

- **Experiment Tracking**: MLflow, Weights & Biases
- **Orchestration**: Prefect, Apache Airflow
- **Monitoring**: Evidently AI, Grafana
- **Data Validation**: Great Expectations

### Infraestructura

- **Compute**: GPU con 16GB VRAM (RTX 4090 o A100)
- **Storage**: 500GB SSD para datos históricos
- **Cloud**: AWS/GCP con Spot Instances para experimentación
```

---

## 🎓 9. Mejores Prácticas y Lecciones de la Industria

### 9.1 Anti-Patrones Comunes a Evitar

```markdown
## ❌ Errores Frecuentes en Predicción de Crypto

### 1. Data Leakage

**Problema**: Usar información futura en entrenamiento
**Solución**: Stride = horizon en splits, validación temporal estricta

### 2. Overfitting a Bull Markets

**Problema**: Modelo solo funciona en mercados alcistas
**Solución**: Validar en ≥ 3 regímenes diferentes, penalizar varianza

### 3. Ignorar Costes de Transacción

**Problema**: Backtesting optimista sin fees/slippage
**Solución**: Incluir 0.1% fee + 0.05% slippage en todas las simulaciones

### 4. Look-Ahead Bias en Indicadores

**Problema**: Calcular RSI/MACD con datos futuros
**Solución**: Asegurar que indicadores usan solo información hasta t-1

### 5. Usar Accuracy para Predicción de Precios

**Problema**: Métrica no apropiada para regresión
**Solución**: MAPE/RMSE para precios, Directional Accuracy para dirección

### 6. No Validar Estacionariedad

**Problema**: Asumir que relaciones se mantienen en el tiempo
**Solución**: Tests periódicos de concept drift, reentrenamiento adaptativo

### 7. Feature Explosion

**Problema**: 100+ variables sin justificación
**Solución**: Feature selection riguroso, máximo 20 variables finales

### 8. Horizontes No Realistas

**Problema**: Predecir 60 días con MAPE 5%
**Solución**: Análisis de degradación, horizontes conservadores

### 9. Falta de Intervalos de Confianza

**Problema**: Solo predecir punto, no incertidumbre
**Solución**: Quantile regression, intervalos de predicción

### 10. No Documentar Decisiones

**Problema**: Experimentos no reproducibles
**Solución**: Logging exhaustivo con MLflow, notebooks versionados
```

### 9.2 Heurísticas de Oro

```markdown
## ⭐ Reglas de Oro para Predicción de Crypto

1. **Simplicidad Primero**: Baseline debe ser sólido antes de complicar
2. **Ratio 4:1**: Lookback ≈ 4x Horizon (ej: 28d lookback para 7d horizon)
3. **Top-10 Features**: 80% de poder predictivo viene de 10 variables
4. **100 Splits Mínimo**: Validación robusta requiere ≥ 100 walk-forward splits
5. **Degradación < 200%**: Si error en 30d > 3x error en 7d, reducir horizonte
6. **Sharpe > 1**: Post-costes, estrategia debe superar Sharpe 1.0
7. **Reentrenar Semanalmente**: Crypto evoluciona rápido, modelos se degradan
8. **Multicolinealidad VIF < 10**: Evitar redundancia en features
9. **Train/Val/Test = 70/15/15**: Proporción estándar para series temporales
10. **Ensemble > Single**: Promedio de 3-5 modelos suele superar modelo único
11. **Quantiles siempre**: Predecir P10, P50, P90 para gestión de riesgo
12. **Documentar Fallos**: Experimentos fallidos son tan valiosos como exitosos
13. **Benchmark contra BTC**: Si no superas "comprar y holdear BTC", replantear
14. **Monitorear Drift**: Revisar PSI/KS-test semanalmente
15. **Interpretabilidad No Negociable**: Si no entiendes por qué predice, no confíes
```

---

## 📚 10. Referencias y Recursos Adicionales

### 10.1 Papers Fundamentales

1. **Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting** (Lim et al., 2021)
   - VSN methodology, attention mechanisms

2. **N-BEATS: Neural basis expansion analysis for interpretable time series forecasting** (Oreshkin et al., 2020)
   - Interpretable architecture

3. **Forecasting cryptocurrency volatility: A new approach** (Katsiampa, 2017)
   - Volatility modeling in crypto

4. **On the predictability of cryptocurrency returns** (Hou et al., 2021)
   - Empirical evidence on predictability

### 10.2 Datasets Públicos

- **Kaggle Crypto Dataset**: Historical OHLCV for top 100 cryptos
- **Glassnode Free Tier**: Basic on-chain metrics
- **Alternative.me API**: Fear & Greed Index
- **CoinGecko API**: Free tier con rate limits razonables

### 10.3 Herramientas y Librerías

```text
Essential Libraries:
- pytorch-forecasting: TFT implementation
- darts: Multiple models, easy API
- pandas-ta: 130+ technical indicators
- shap: Model interpretability
- mlflow: Experiment tracking
- prefect: Workflow orchestration
- great-expectations: Data validation
- evidently: Drift detection

Recommended IDE Setup:
- Jupyter Lab con extensiones (variable inspector, git)
- VSCode con Python + Jupyter extensions
- DVC para versionado de datasets grandes
```

---

## ✅ Checklist Final de Implementación

```markdown
## Checklist Completo del Proyecto

### Fase 1: Datos ✓

- [ ] OHLCV diario descargado para BTC, ETH (mínimo 3 años)
- [ ] OHLCV horario descargado para últimos 12 meses
- [ ] Variables on-chain integradas (hash rate, active addresses)
- [ ] Fear & Greed Index descargado
- [ ] Data quality checks implementados
- [ ] EDA completo documentado en notebook

### Fase 2: Feature Engineering ✓

- [ ] 15-20 indicadores técnicos calculados
- [ ] Transformaciones aplicadas (log-returns, diff)
- [ ] Análisis de correlación completado
- [ ] Granger causality test ejecutado
- [ ] Mutual information calculado
- [ ] Multicolinealidad verificada (VIF < 10)

### Fase 3: Optimización de Ventanas ✓

- [ ] Grid search de lookback ejecutado (30, 60, 90 días)
- [ ] Grid search de horizon ejecutado (1, 3, 7, 14, 30 días)
- [ ] Análisis de degradación completado
- [ ] Configuración óptima seleccionada y documentada

### Fase 4: Modelado ✓

- [ ] Baseline ARIMA/LSTM implementado
- [ ] Modelo intermedio (GRU + Attention) implementado
- [ ] TFT entrenado con VSN
- [ ] Hyperparameter tuning completado
- [ ] SHAP analysis ejecutado
- [ ] Intervalos de confianza (quantiles) generados

### Fase 5: Validación ✓

- [ ] Walk-forward validation con 100 splits completado
- [ ] Backtesting con costes de transacción ejecutado
- [ ] Análisis por regímenes de mercado completado
- [ ] Todos los criterios de aprobación cumplidos
- [ ] Comparación con baselines (naive, ARIMA) favorable
- [ ] Ensemble de modelos evaluado

### Fase 6: Producción ✓

- [ ] Pipeline de inferencia implementado (Prefect)
- [ ] Monitoreo de drift configurado (Evidently)
- [ ] Dashboard de métricas en producción (Grafana)
- [ ] Sistema de alertas configurado
- [ ] Documentación técnica completa
- [ ] Plan de reentrenamiento automatizado

### Documentación ✓

- [ ] README.md con instrucciones de setup
- [ ] Notebooks de EDA versionados
- [ ] Informe ejecutivo de resultados
- [ ] Logs de experimentos en MLflow
- [ ] Código documentado y testeado
- [ ] Presentación de resultados preparada
```

---

## 🎯 Conclusión y Próximos Pasos Inmediatos

### Acciones para Iniciar (Próximas 48 horas)

1. **Setup del Entorno**

   ```bash
   # Crear environment
   conda create -n crypto-forecasting python=3.10
   conda activate crypto-forecasting

   # Instalar dependencias
   pip install torch pytorch-forecasting darts pandas-ta shap mlflow prefect
   ```

2. **Descarga de Datos Inicial**
   - Registrar cuenta en Binance API (gratuito)
   - Descargar BTC/USDT y ETH/USDT daily (2020-2024)
   - Descargar Fear & Greed Index

3. **EDA Exploratorio**
   - Crear notebook inicial
   - Visualizar series temporales
   - Calcular estadísticas descriptivas
   - Identificar eventos extremos

4. **Implementar Baseline Simple**
   - Modelo persistence (último valor)
   - LSTM de 2 capas
   - Evaluar en últimos 3 meses

### Expectativas Realistas

- **Semanas 1-4**: Experimentación intensiva, muchos fallos
- **Semanas 5-8**: Primeros modelos prometedores
- **Semanas 9-12**: Refinamiento y productivización

**MAPE Esperado Realista**:

- Corto plazo (7d): 4-7%
- Medio plazo (30d): 10-18%

Cualquier resultado mejor es excepcional y debe ser validado exhaustivamente para evitar overfitting.
