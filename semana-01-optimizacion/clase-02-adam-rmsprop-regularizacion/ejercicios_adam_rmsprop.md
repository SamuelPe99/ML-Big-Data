# Ejercicios · RMSprop y Adam

**Machine Learning y Razonamiento Aproximado · Maestría**

Cinco ejercicios, en parejas, unos 40 minutos. Los tres primeros se hacen con calculadora; los dos últimos, en Python. Las fórmulas están en la [guía de RMSprop y Adam](rmsprop_adam.md).

Para los ejercicios 1 a 3 usa el valle alargado, con $`c=25`$:

```math
J(u,v)=\frac{1}{2}(u^2+25\,v^2),\qquad \nabla J=(u,\;25v)
```

Punto de inicio $`(u,v)=(4,\;0.8)`$, con $`\varepsilon`$ despreciable en los cálculos a mano. Redondea a 4 decimales.

## 1 · Dos pasos de RMSprop

Usa $`\eta=0.1`$, $`\rho=0.9`$ y $`v_0=0`$.

1. Calcula el gradiente, la memoria $`v_1`$ y el nuevo punto.
2. Repite para un segundo paso.
3. En el primer paso, ¿cuánto se mueve cada coordenada? ¿Por qué, si los gradientes son tan distintos?

## 2 · Dos pasos de Adam

Usa $`\eta=0.1`$, $`\beta_1=0.9`$, $`\beta_2=0.999`$ y $`m_0=v_0=0`$.

1. Calcula $`m_1`$, $`v_1`$, sus valores corregidos y el nuevo punto.
2. Repite para un segundo paso.
3. Compara el primer paso con el de RMSprop. ¿Cuál es más largo?

## 3 · ¿Para qué sirve la corrección?

Repite el **primer** paso de Adam usando $`m_1`$ y $`v_1`$ **sin corregir**.

1. ¿Cuánto mide el paso ahora en cada coordenada?
2. ¿Cuántas veces cambia respecto al paso corregido?
3. Explica en una frase qué problema evita la corrección.

## 4 · Programa los dos métodos

Completa las líneas marcadas con `...`. No necesitas instalar nada.

```python
from math import sqrt

def gradiente(p, c=25):
    u, v = p
    return [u, c * v]

def paso_rmsprop(p, g, mem, eta=0.1, rho=0.9, eps=1e-8):
    for i in range(len(p)):
        mem[i] = ...          # memoria del tamaño
        p[i] = ...            # actualización
    return p, mem

def paso_adam(p, g, m, v, t, eta=0.1, b1=0.9, b2=0.999, eps=1e-8):
    for i in range(len(p)):
        m[i] = ...            # memoria de la dirección
        v[i] = ...            # memoria del tamaño
        m_c = ...             # corrección de m
        v_c = ...             # corrección de v
        p[i] = ...            # actualización
    return p, m, v
```

Comprueba con este bloque. Los números deben coincidir con tus cálculos de los ejercicios 1 y 2.

```python
p, mem = [4.0, 0.8], [0.0, 0.0]
for t in (1, 2):
    p, mem = paso_rmsprop(p, gradiente(p), mem)
    print("RMSprop paso", t, [round(x, 4) for x in p])

p, m, v = [4.0, 0.8], [0.0, 0.0], [0.0, 0.0]
for t in (1, 2):
    p, m, v = paso_adam(p, gradiente(p), m, v, t)
    print("Adam    paso", t, [round(x, 4) for x in p])
```

## 5 · Compara y concluye

Ejecuta este bloque después del ejercicio 4.

```python
def perdida(p, c):
    return 0.5 * (p[0] * p[0] + c * p[1] * p[1])

def entrenar(metodo, c, eta, pasos):
    p, m, v = [4.0, 0.8], [0.0, 0.0], [0.0, 0.0]
    for t in range(1, pasos + 1):
        g = gradiente(p, c)
        if metodo == "GD":
            p = [p[i] - eta * g[i] for i in range(2)]
        elif metodo == "RMSprop":
            p, v = paso_rmsprop(p, g, v, eta)
        else:
            p, m, v = paso_adam(p, g, m, v, t, eta)
    return perdida(p, c)

for c in (25, 100):
    for eta in (0.01, 0.05, 0.1):
        fila = [f"{met}: {entrenar(met, c, eta, 50):.3g}" for met in ("GD", "RMSprop", "Adam")]
        print(f"c={c:<4} eta={eta:<5}", " | ".join(fila))
```

1. ¿Con qué combinaciones GD se vuelve inestable? Relaciónalo con la condición $`\eta<2/c`$.
2. Al pasar de $`c=25`$ a $`c=100`$, ¿qué método cambia más y cuál menos?
3. ¿Hay un método que gane en todas las filas? Justifica con los números.
4. Cambia los 50 pasos por 200. ¿Se mantiene tu conclusión?
