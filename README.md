# Machine Learning y Razonamiento Aproximado

Material del curso, organizado por semanas. Maestría en Big Data y Ciencia de Datos con mención en Inteligencia Artificial · Período académico 2 · Modalidad en línea.

## El curso en números

| | Total | Por semana |
| --- | --- | --- |
| Duración | 4 semanas | |
| Sesiones sincrónicas con el docente | 8 sesiones de 2 horas (16 h) | 2 sesiones (4 h) |
| Práctica en el aula virtual | 32 h | unas 8 h |
| Trabajo autónomo | 96 h | unas 24 h |
| **Total** | **144 h** | **unas 36 h** |

## Las cuatro semanas

| Semana | Tema | Sesiones | Evaluación |
| --- | --- | --- | --- |
| [1](semana-01-optimizacion/) | Técnicas avanzadas de optimización y su impacto en la precisión de los modelos | 1. Optimización convexa y métodos de gradiente · 2. Adam, RMSprop y regularización | Ejercicios, laboratorios y examen en línea |
| [2](semana-02-logica-difusa/) | Razonamiento aproximado con lógica difusa y decisión bajo incertidumbre | 3. Diseño de sistemas difusos · 4. Lógica difusa con ML e incertidumbre | Informe, ejercicios y examen en línea |
| [3](semana-03-sesgos/) | Detección y reducción de sesgos en datos y modelos | 5. Medición de sesgos · 6. Mitigación y aprendizaje consciente de la equidad | Informe, trabajo con exposición y examen en línea |
| [4](semana-04-etica-explicabilidad/) | Aspectos éticos y legales de los sistemas de decisión automatizada | 7. Normativas y dilemas éticos · 8. Transparencia y explicabilidad | Participación, proyecto integrador y examen final |

El [proyecto integrador](proyecto-integrador/) atraviesa las cuatro semanas: cada semana el grupo le suma una pieza.

El material de cada clase se publica antes de la sesión. Las carpetas que todavía no tienen material indican qué se verá.

## Cómo abrir los cuadernos

**Opción 1, Google Colab (recomendada):** entra a [colab.research.google.com](https://colab.research.google.com), elige *Archivo > Abrir cuaderno > GitHub*, pega la dirección de este repositorio y abre el cuaderno de la clase. No necesitas instalar nada.

**Opción 2, en tu computadora:**

```bash
git clone <direccion-de-este-repositorio>
cd ml-razonamiento-aproximado
python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

## Estructura

```
├── README.md                         este archivo
├── requirements.txt                  dependencias de Python
├── semana-01-optimizacion/
│   ├── clase-01-optimizacion-convexa/
│   └── clase-02-adam-rmsprop-regularizacion/
├── semana-02-logica-difusa/
│   ├── clase-03-sistemas-difusos/
│   └── clase-04-difuso-ml-incertidumbre/
├── semana-03-sesgos/
│   ├── clase-05-medicion-de-sesgos/
│   └── clase-06-mitigacion-equidad/
├── semana-04-etica-explicabilidad/
│   ├── clase-07-normativas-dilemas-eticos/
│   └── clase-08-transparencia-explicabilidad/
└── proyecto-integrador/
```

## Bibliografía básica

- Raschka, S. y Mirjalili, V. (2019). *Python Machine Learning* (2.ª ed.). Marcombo. En eLibro.
- Bobadilla, J. (2020). *Machine Learning y Deep Learning: usando Python, Scikit y Keras*. MA Editorial. En eLibro.
- García Serrano, A. (2016). *Inteligencia Artificial: fundamentos, práctica y aplicaciones* (2.ª ed.). Alfaomega.
