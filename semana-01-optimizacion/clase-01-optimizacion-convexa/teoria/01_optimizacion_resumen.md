# Aprender es optimizar

Resumen de la teoría de la clase 1. Las fórmulas se ven bien en GitHub; si usas otro visor, búscalas entre signos `$`.

## 1. Modelo, pérdida y parámetros

Entrenar un modelo es buscar los parámetros $w$ que hacen mínima una **función de pérdida** $L(w)$, que mide cuánto se equivoca el modelo con los datos de entrenamiento:

$$w^\* = \arg\min_w L(w)$$

En regresión logística el modelo da una probabilidad

$$p_i = \sigma(x_i^\top w), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}$$

y la pérdida es la **entropía cruzada** (log loss):

$$L(w) = -\frac{1}{n} \sum_{i=1}^{n} \Big[ y_i \log p_i + (1 - y_i) \log(1 - p_i) \Big]$$

## 2. Convexidad

Una función es **convexa** si el segmento entre dos puntos de su gráfica nunca queda por debajo de la gráfica:

$$L(\lambda a + (1-\lambda) b) \le \lambda L(a) + (1-\lambda) L(b), \qquad 0 \le \lambda \le 1$$

Formas prácticas de comprobarlo:

- en una variable, $f''(x) \ge 0$ en todo el dominio;
- en varias variables, la matriz hessiana es semidefinida positiva (todos sus valores propios son $\ge 0$).

**Por qué importa:** en una función convexa todo mínimo local es un mínimo global. Si el descenso de gradiente converge, llegó a la mejor solución posible.

| Pérdida | ¿Convexa en $w$? |
| --- | --- |
| Mínimos cuadrados (regresión lineal) | Sí |
| Entropía cruzada (regresión logística) | Sí |
| Bisagra (SVM lineal) | Sí |
| Cualquier pérdida de una red neuronal con capas ocultas | No: hay muchos mínimos locales y puntos de silla |

## 3. El gradiente y la regla de actualización

El gradiente $\nabla L(w)$ apunta hacia donde la pérdida **sube** más rápido. Para bajar, damos un paso en la dirección contraria:

$$w_{t+1} = w_t - \eta \, \nabla L(w_t)$$

$\eta$ es la **tasa de aprendizaje**. Para la regresión logística, el gradiente tiene una forma muy simple:

$$\nabla L(w) = \frac{1}{n} X^\top (p - y)$$

## 4. Tres formas de calcular el gradiente

| Variante | Datos por paso | Ventaja | Desventaja |
| --- | --- | --- | --- |
| Por lotes (*batch*) | Todos los $n$ ejemplos | Camino suave y estable | Cada paso es caro con datos grandes |
| Estocástico (SGD) | 1 ejemplo | Pasos baratos | Camino muy ruidoso |
| Por minilotes | $b$ ejemplos (por ejemplo, 32) | Equilibrio entre ambos; aprovecha la GPU | Hay que elegir $b$ |

Una **época** es una pasada completa por los datos de entrenamiento.

## 5. La tasa de aprendizaje

- **Muy baja:** la pérdida baja, pero tan despacio que necesitas miles de iteraciones.
- **Adecuada:** la pérdida baja rápido y se estabiliza.
- **Muy alta:** el algoritmo se pasa del mínimo, oscila o la pérdida crece sin control.

Ejemplo en una variable: con $f(x) = (x-3)^2$ la actualización es $x_{t+1} - 3 = (1 - 2\eta)(x_t - 3)$. Converge si $|1 - 2\eta| < 1$, es decir, si $0 < \eta < 1$.

En general, si la curvatura de la pérdida está acotada por una constante $L$ (función $L$-suave), cualquier $\eta < 2/L$ garantiza que la pérdida baja en cada paso.

## 6. La escala de las variables

Si una variable va de 0 a 4000 y otra de 0 a 0,1, la superficie de pérdida queda como un valle muy alargado. El gradiente apunta casi siempre hacia las paredes del valle y el algoritmo avanza en zigzag. La tasa que sirve para la variable grande es diminuta para la pequeña.

**Estandarizar** ($z = (x - \mu)/\sigma$) deja todas las variables en una escala comparable, el valle se vuelve más redondo y el descenso llega mucho más rápido.

Regla práctica: el escalador se ajusta **solo con los datos de entrenamiento** y luego se aplica a los de prueba.

## Próxima clase

Momento, RMSprop y Adam (cómo acelerar el descenso cuando el valle es difícil) y regularización para evitar el sobreajuste.
