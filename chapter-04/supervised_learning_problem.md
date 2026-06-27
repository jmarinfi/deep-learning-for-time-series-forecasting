# Transformación de Series Temporales a Problema de Aprendizaje Supervisado

## Concepto Principal

Se transformarán las series temporales a un problema de aprendizaje supervisado, tanto para clasificación como regresión, mediante técnicas de sliding windows. Esta transformación permite acceder al conjunto completo de algoritmos de machine learning estándar (lineales y no lineales) para resolver el problema.

El aprendizaje supervisado se basa en aprender la función de mapeo $Y = f(X)$ donde $X$ son las variables de entrada e $y$ es la variable de salida. El proceso se asemeja a un profesor supervisando el aprendizaje: conocemos las respuestas correctas y el algoritmo hace predicciones iterativas sobre los datos de entrenamiento, corrigiéndose mediante actualizaciones hasta alcanzar un nivel de rendimiento aceptable.

## Método de Sliding Window

La técnica de sliding window (también llamada *lag method* en estadística) utiliza pasos de tiempo previos como variables de entrada para predecir el siguiente paso de tiempo como variable de salida. El número de pasos de tiempo previos se denomina *window width* o *size of the lag*.

### Consideraciones Importantes

Habrá que decidir de forma sistemática el tamaño de la ventana previa y del lag. Esta decisión es crítica ya que:

- El ancho de la ventana puede incrementarse para incluir más pasos de tiempo previos
- Se debe preservar el orden de las observaciones al entrenar el modelo supervisado
- Las primeras y últimas filas del dataset transformado pueden necesitar eliminarse al no tener valores previos o futuros completos
- Se requiere experimentación cuidadosa para encontrar un ancho de ventana que resulte en un rendimiento aceptable del modelo

## Series Temporales Multivariadas

Habrá que considerar que trabajaremos con series multivariadas, lo cual añade complejidad al diseño de las ventanas previas y de los lags.

Las series multivariadas son datasets donde se observan dos o más variables en cada momento temporal, a diferencia de las series univariadas (una única variable). El análisis de series temporales multivariadas es considerablemente más complejo que el univariado. De hecho, es aquí donde el machine learning tiene su *sweet spot*, ya que los métodos clásicos suelen presentar un rendimiento deficiente con este tipo de datos.

En el caso multivariado, al reformular el problema:

- Se utilizan los valores del paso de tiempo previo de todas las variables como entradas
- También está disponible el valor del siguiente paso de tiempo de las variables predictoras
- Se pueden predecir una o múltiples variables objetivo

Algunos métodos de aprendizaje supervisado, como las redes neuronales artificiales, pueden manejar la predicción de múltiples valores de salida sin modificaciones significativas.

## Predicción de Múltiples Pasos

Aunque existe la posibilidad de diseñar sliding windows para predicciones de múltiples pasos (*multi-step forecasting*), nuestro problema se enfocará en la predicción de un solo paso (*one-step forecast*).

La predicción de un solo paso (t+1) es más simple y directa, mientras que la predicción de múltiples pasos (dos o más pasos futuros) aumenta la carga sobre las variables de entrada, ya que el modelo debe predecir varios valores futuros con la misma información de entrada.
