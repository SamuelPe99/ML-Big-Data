# Clase 2. Adam, RMSprop y regularización

Machine Learning y Razonamiento Aproximado · Semana 1 · Sesión sincrónica de 2 horas

> El material de esta clase (teoría, cuadernos y ejercicios) se publica en esta carpeta antes de la sesión.

Al terminar esta clase vas a poder comparar optimizadores por su velocidad y estabilidad, aplicar regularización L1, L2, dropout y parada temprana, y leer una curva de aprendizaje para detectar sobreajuste.

## Temas

- Problemas del gradiente simple: valles alargados, mesetas y puntos de silla.
- Momento y momento de Nesterov.
- Tasas adaptativas: AdaGrad y RMSprop.
- Adam: momento más tasa adaptativa, con corrección de sesgo.
- Sesgo y varianza; sobreajuste y subajuste.
- Regularización L2 (Ridge), L1 (Lasso) y elastic net.
- Dropout, parada temprana y normalización por lotes.
- Validación cruzada para elegir hiperparámetros.

## Práctica

Laboratorio 2: la misma red en Keras con SGD, RMSprop y Adam sobre Fashion-MNIST; regularización L2 y parada temprana; camino de regularización de Lasso y Ridge en un problema tabular.

**Datos:** Fashion-MNIST (se descarga desde Keras) y California housing (incluido en scikit-learn).
