# Clase 1. Optimización convexa y métodos de gradiente

Machine Learning y Razonamiento Aproximado · Semana 1 · Sesión sincrónica de 2 horas

Al terminar esta clase vas a poder:

- reconocer cuándo una función de pérdida es convexa y por qué eso importa;
- implementar el descenso de gradiente para una regresión logística con NumPy;
- elegir una tasa de aprendizaje y explicar qué pasa si es muy alta o muy baja;
- explicar por qué estandarizar los datos acelera la convergencia.

## Agenda

| Minuto | Actividad | Material |
| --- | --- | --- |
| 0 a 15 | Presentación: sílabo, evaluación, aula virtual y proyecto integrador | Aula virtual |
| 15 a 25 | Diagnóstico rápido | [`ejercicios/diagnostico.md`](ejercicios/diagnostico.md) |
| 25 a 70 | Teoría: aprender es optimizar | [`teoria/01_optimizacion_resumen.md`](teoria/01_optimizacion_resumen.md) |
| 70 a 90 | Demostración en vivo | [`notebooks/00_demo_en_vivo.ipynb`](notebooks/00_demo_en_vivo.ipynb) |
| 90 a 110 | Laboratorio 1, partes A y B | [`notebooks/01_lab_descenso_gradiente.ipynb`](notebooks/01_lab_descenso_gradiente.ipynb) |
| 110 a 120 | Cierre y tareas de la semana | Este archivo |

## Cómo abrir los cuadernos

Sigue las instrucciones del [README principal](../../README.md#cómo-abrir-los-cuadernos). Si trabajas en tu computadora, instala las dependencias con el `requirements.txt` de la raíz del repositorio.

## Contenido

```
├── README.md
├── teoria/
│   └── 01_optimizacion_resumen.md       resumen de la teoría con fórmulas
├── notebooks/
│   ├── 00_demo_en_vivo.ipynb            lo que el docente muestra en clase
│   └── 01_lab_descenso_gradiente.ipynb  laboratorio 1, para completar
├── ejercicios/
│   ├── diagnostico.md                   5 preguntas para empezar
│   └── actividad1_ejercicios.md         ejercicios a mano (actividad 1)
└── datos/
    └── README.md                        de dónde salen los datos
```

## Tareas de la semana

1. **Laboratorio 1:** termina las partes C, D, E y F del cuaderno y súbelo al aula virtual.
2. **Actividad 1:** resuelve a mano los ejercicios de [`ejercicios/actividad1_ejercicios.md`](ejercicios/actividad1_ejercicios.md).
3. **Foro:** escribe qué tasa de aprendizaje elegiste en el laboratorio y por qué.
4. **Lectura:** Raschka, S. y Mirjalili, V. (2019). *Python Machine Learning* (2.ª ed.), capítulo 2. Disponible en eLibro.

Las fechas de entrega están en el aula virtual.
