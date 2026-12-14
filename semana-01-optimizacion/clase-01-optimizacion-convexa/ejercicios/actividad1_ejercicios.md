# Actividad 1. Convexidad y gradientes a mano

Resuelve a mano (o en papel escaneado) y sube tus respuestas al aula virtual. Justifica cada respuesta.

## Convexidad

1. ¿Es convexa $f(x) = x^2 + e^x$ en todos los reales?
2. ¿Es convexa $f(x) = x^3$ en todos los reales? ¿Y si solo consideras $x \ge 0$?
3. Calcula la hessiana de $f(w_1, w_2) = w_1^2 + w_1 w_2 + w_2^2$ y decide si $f$ es convexa.
4. Explica con tus palabras por qué en una función convexa un mínimo local es también global.

## Gradientes

5. Para la regresión lineal con pérdida $L(w) = \frac{1}{n} \lVert Xw - y \rVert^2$, calcula $\nabla L(w)$.
6. Demuestra que $\sigma'(z) = \sigma(z)\,(1 - \sigma(z))$.
7. Usa el resultado anterior para demostrar que el gradiente de la entropía cruzada es $\nabla L(w) = \frac{1}{n} X^\top (p - y)$.

## Descenso de gradiente

8. Aplica dos pasos de descenso de gradiente a $f(x) = (x - 3)^2$, empezando en $x_0 = 0$ con $\eta = 0{,}25$.
9. Para $f(x) = a x^2$ con $a > 0$, ¿para qué valores de $\eta$ converge el descenso de gradiente? ¿Qué pasa exactamente con $\eta = 1/a$?
10. Un modelo logístico tiene $w = (0, 0)$ (el primer componente es el sesgo). Llega un solo ejemplo con $x = (1, 2)$ y $y = 1$. Calcula $p$, el gradiente y el nuevo $w$ con $\eta = 0{,}1$.
