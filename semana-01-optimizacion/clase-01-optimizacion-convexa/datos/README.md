# Datos

Esta clase usa el dataset **Breast Cancer Wisconsin (Diagnostic)**, que viene incluido en scikit-learn, así que no hay que descargar nada:

```python
from sklearn.datasets import load_breast_cancer
X, y = load_breast_cancer(return_X_y=True)
```

- 569 tumores, 30 variables numéricas calculadas a partir de imágenes de biopsias (radio, textura, área, suavidad, etc.).
- `y = 1` significa tumor benigno y `y = 0` maligno (el 62,7 % son benignos).
- Las variables tienen escalas muy distintas: varias no pasan de 0,1 y el área llega a 4254. Eso es justamente lo que vamos a estudiar en la parte D del laboratorio.

Fuente original: UCI Machine Learning Repository, Wolberg, Street y Mangasarian (1995).
