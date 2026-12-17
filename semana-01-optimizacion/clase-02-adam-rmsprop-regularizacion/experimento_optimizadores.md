# Experimento: comparación de optimizadores

Material complementario. Cuaderno original de **velascoluis**, con código de los ejemplos de TensorFlow y Keras.

Se entrena una red neuronal con ocho optimizadores en cuatro problemas:

1. Predecir precios de casas (Boston).
2. Reconocer prendas de ropa en imágenes (Fashion-MNIST).
3. Saber si una reseña de cine es positiva o negativa (IMDB).
4. Predecir la temperatura a partir de datos anteriores.

**Optimizadores:** Adadelta, Adagrad, Adam, Adamax, Ftrl, Nadam, RMSprop y SGD (sin momentum). Todos usan los valores que trae Keras.

**Antes de ejecutar:**

- Tarda mucho: cada experimento entrena ocho modelos.
- Se escribió para TensorFlow 2.2. El código se ajustó para que funcione en la versión actual de Colab.
- Los resultados guardados en el cuaderno se obtuvieron con un número de vueltas distinto al del código.

**Para ejecutar:** copia cada bloque en orden en una misma sesión o [abre el cuaderno en Colab](https://colab.research.google.com/github/SamuelPe99/ML-Big-Data/blob/main/semana-01-optimizacion/clase-02-adam-rmsprop-regularizacion/02_experimento_optimizadores.ipynb).

## Configuración general

`EPOCHS` es el número de vueltas completas sobre los datos. También se crea la lista de optimizadores.

```python
import tensorflow as tf
from tensorflow import keras
import numpy as np

print("TF version:" + tf.__version__)
print(tf.config.list_physical_devices('GPU'))

EPOCHS = 50
optimizers_list = [
    tf.keras.optimizers.Adadelta(),
    tf.keras.optimizers.Adagrad(),
    tf.keras.optimizers.Adam(),
    tf.keras.optimizers.Adamax(),
    tf.keras.optimizers.Ftrl(),
    tf.keras.optimizers.Nadam(),
    tf.keras.optimizers.RMSprop(), 
    tf.keras.optimizers.SGD()
]
```

## Experimento 1 · Precios de casas

Problema de **regresión**: predecir un número.

### 1.1 · Preparar los datos

Se mezclan los datos y se ponen todas las variables en una escala parecida (**normalizar**).

```python
boston_housing = keras.datasets.boston_housing
(train_data, train_labels), (test_data, test_labels) = boston_housing.load_data()
order = np.argsort(np.random.random(train_labels.shape))
train_data = train_data[order]
train_labels = train_labels[order]
mean = train_data.mean(axis=0)
std = train_data.std(axis=0)
train_data = (train_data - mean) / std
test_data = (test_data - mean) / std
```

### 1.2 · Entrenar

Se entrena una red con cada optimizador. La pérdida es el error cuadrático medio (MSE) y además se muestra el error absoluto medio (MAE).

```python
results = {}
history = {}
for base_optimizer in optimizers_list:
    # Copia nueva: un optimizador ya usado no sirve para otro modelo
    optimizer = base_optimizer.__class__.from_config(base_optimizer.get_config())
    model = keras.Sequential([
    keras.layers.Dense(64, activation=tf.nn.relu, 
                       input_shape=(train_data.shape[1],)),
    keras.layers.Dense(64, activation=tf.nn.relu),
    keras.layers.Dense(1)])
    model.compile(loss='mse',optimizer=optimizer,metrics=['mae'])
    optimizer_key = str(type(optimizer).__name__)
    history[optimizer_key] = model.fit(train_data, train_labels, epochs=EPOCHS,validation_split=0.2)
    results[optimizer_key] = {}
    results[optimizer_key]["loss"] = history[optimizer_key].history['loss'][-1]
    results[optimizer_key]["val_loss"] = history[optimizer_key].history['val_loss'][-1]
```

### 1.3 · Resultados

`loss` es el error con los datos de entrenamiento y `val_loss`, con datos apartados para comprobar.

```python
import matplotlib.pyplot as plt
import pandas as pd
df_results = pd.DataFrame(results)
df_results.plot.bar()
```

```python
import matplotlib.pyplot as plt
import pandas as pd
plt.figure()
plt.xlabel('epoch')
plt.ylabel('Loss')
for optimizer in history:
  hist = pd.DataFrame(history[optimizer].history)
  plt.plot(history[optimizer].epoch, np.array(hist['loss']), 
           label='Train Loss '+optimizer)
  plt.plot(history[optimizer].epoch, np.array(hist['val_loss']),
           label = 'Val loss '+optimizer)
plt.legend()
```

## Experimento 2 · Imágenes de ropa

Problema de **clasificación** en 10 categorías con una red convolucional, un tipo de red pensada para imágenes.

### 2.1 · Preparar los datos

Se llevan los píxeles a valores entre 0 y 1 y se separan 100 imágenes para comprobar.

```python
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
x_train = x_train.astype('float32') / 255
x_test = x_test.astype('float32') / 255
(x_train, x_valid) = x_train[100:], x_train[:100] 
(y_train, y_valid) = y_train[100:], y_train[:100]
w, h = 28, 28
x_train = x_train.reshape(x_train.shape[0], w, h, 1)
x_valid = x_valid.reshape(x_valid.shape[0], w, h, 1)
x_test = x_test.reshape(x_test.shape[0], w, h, 1)
y_train = tf.keras.utils.to_categorical(y_train, 10)
y_valid = tf.keras.utils.to_categorical(y_valid, 10)
y_test = tf.keras.utils.to_categorical(y_test, 10)
```

### 2.2 · Entrenar

`Dropout` apaga neuronas al azar durante el entrenamiento para que el modelo no memorice.

```python
results = {}
history = {}
for base_optimizer in optimizers_list:
    # Copia nueva: un optimizador ya usado no sirve para otro modelo
    optimizer = base_optimizer.__class__.from_config(base_optimizer.get_config())
    model = tf.keras.Sequential()
    model.add(tf.keras.Input(shape=(28,28,1)))
    model.add(tf.keras.layers.Conv2D(filters=64, kernel_size=2, padding='same', activation='relu'))
    model.add(tf.keras.layers.MaxPooling2D(pool_size=2))
    model.add(tf.keras.layers.Dropout(0.3))
    model.add(tf.keras.layers.Conv2D(filters=32, kernel_size=2, padding='same', activation='relu'))
    model.add(tf.keras.layers.MaxPooling2D(pool_size=2))
    model.add(tf.keras.layers.Dropout(0.3))
    model.add(tf.keras.layers.Flatten())
    model.add(tf.keras.layers.Dense(256, activation='relu'))
    model.add(tf.keras.layers.Dropout(0.5))
    model.add(tf.keras.layers.Dense(10, activation='softmax'))
    model.compile(loss='categorical_crossentropy',
             optimizer=optimizer,
             metrics=['accuracy'])
    optimizer_key = str(type(optimizer).__name__)
    history[optimizer_key] = model.fit(x_train,y_train,batch_size=64,epochs=EPOCHS,validation_data=(x_valid, y_valid))
    results[optimizer_key] = {}
    results[optimizer_key]["loss"] = history[optimizer_key].history['loss'][-1]
    results[optimizer_key]["val_loss"] = history[optimizer_key].history['val_loss'][-1]
```

### 2.3 · Resultados

Compara las barras finales y las curvas de cada optimizador.

```python
import matplotlib.pyplot as plt
import pandas as pd
df = pd.DataFrame(results)
df.plot.bar()
```

```python
import matplotlib.pyplot as plt
import pandas as pd
plt.figure()
plt.xlabel('epoch')
plt.ylabel('Loss')
for optimizer in history:
  hist = pd.DataFrame(history[optimizer].history)
  plt.plot(history[optimizer].epoch, np.array(hist['loss']), 
           label='Train Loss '+optimizer)
  plt.plot(history[optimizer].epoch, np.array(hist['val_loss']),
           label = 'Val loss '+optimizer)
plt.legend()
```

## Experimento 3 · Reseñas de cine

Clasificar cada reseña como positiva o negativa.

### 3.1 · Preparar los datos

Se usan las 5000 palabras más frecuentes y cada reseña se deja en 500 palabras.

```python
top_words = 5000
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.imdb.load_data(num_words=top_words)
max_words = 500
x_train = keras.preprocessing.sequence.pad_sequences(x_train, maxlen=max_words)
x_test = keras.preprocessing.sequence.pad_sequences(x_test, maxlen=max_words)
```

### 3.2 · Entrenar

La red convierte cada palabra en números y busca patrones entre palabras vecinas.

```python
history = {}
results = {}
for base_optimizer in optimizers_list:
    # Copia nueva: un optimizador ya usado no sirve para otro modelo
    optimizer = base_optimizer.__class__.from_config(base_optimizer.get_config())
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Embedding(top_words, 32, input_length=max_words))
    model.add(tf.keras.layers.Conv1D(32, 3, padding='same', activation='relu'))
    model.add(tf.keras.layers.MaxPooling1D())
    model.add(tf.keras.layers.Flatten())
    model.add(tf.keras.layers.Dense(250, activation='relu'))
    model.add(tf.keras.layers.Dense(1, activation='sigmoid'))
    model.compile(loss='binary_crossentropy',
             optimizer=optimizer,
             metrics=['accuracy'])
    optimizer_key = str(type(optimizer).__name__)
    history[optimizer_key] = model.fit(x_train, y_train, validation_data=(x_test, y_test), epochs=EPOCHS, batch_size=128)
    optimizer_key = str(type(optimizer).__name__)
    results[optimizer_key] = {}
    results[optimizer_key]["loss"] = history[optimizer_key].history['loss'][-1]
    results[optimizer_key]["val_loss"] = history[optimizer_key].history['val_loss'][-1]
```

### 3.3 · Resultados

Aquí `val_loss` se mide con los datos de prueba.

```python
import matplotlib.pyplot as plt
import pandas as pd
df = pd.DataFrame(results)
df.plot.bar()
```

```python
import matplotlib.pyplot as plt
import pandas as pd
plt.figure()
plt.xlabel('epoch')
plt.ylabel('Loss')
for optimizer in history:
  hist = pd.DataFrame(history[optimizer].history)
  plt.plot(history[optimizer].epoch, np.array(hist['loss']), 
           label='Train Loss '+optimizer)
  plt.plot(history[optimizer].epoch, np.array(hist['val_loss']),
           label = 'Val loss '+optimizer)
plt.legend()
```

## Experimento 4 · Temperatura

Predecir el siguiente valor de una **serie de tiempo** con una red LSTM, que recuerda valores anteriores.

### 4.1 · Preparar los datos

Con las 20 mediciones anteriores se predice la siguiente. Se descarga un archivo con datos del clima.

```python
import zipfile
import pandas as pd
zip_path = tf.keras.utils.get_file(
    origin='https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip',
    fname='jena_climate_2009_2016.csv.zip')
# Se lee el CSV directamente desde el zip
with zipfile.ZipFile(zip_path) as z:
    df = pd.read_csv(z.open('jena_climate_2009_2016.csv'))
uni_data = df['T (degC)']
uni_data.index = df['Date Time']
uni_data = uni_data.values
uni_train_mean = uni_data[:30000].mean()
uni_train_std = uni_data[:30000].std()
uni_data = (uni_data-uni_train_mean)/uni_train_std
univariate_past_history = 20
univariate_future_target = 0

def univariate_data(dataset, start_index, end_index, history_size, target_size):
  data = []
  labels = []

  start_index = start_index + history_size
  if end_index is None:
    end_index = len(dataset) - target_size

  for i in range(start_index, end_index):
    indices = range(i-history_size, i)
    data.append(np.reshape(dataset[indices], (history_size, 1)))
    labels.append(dataset[i+target_size])
  return np.array(data), np.array(labels)

x_train_uni, y_train_uni = univariate_data(uni_data, 0, 30000,
                                           univariate_past_history,
                                           univariate_future_target)
x_val_uni, y_val_uni = univariate_data(uni_data, 30000, None,
                                       univariate_past_history,
                                       univariate_future_target)

BATCH_SIZE = 256
BUFFER_SIZE = 10000

train_univariate = tf.data.Dataset.from_tensor_slices((x_train_uni, y_train_uni))
train_univariate = train_univariate.cache().shuffle(BUFFER_SIZE).batch(BATCH_SIZE).repeat()

val_univariate = tf.data.Dataset.from_tensor_slices((x_val_uni, y_val_uni))
val_univariate = val_univariate.batch(BATCH_SIZE).repeat()
```

### 4.2 · Entrenar

La pérdida es el error absoluto medio (MAE).

```python
results = {}
EVALUATION_INTERVAL = 200
for base_optimizer in optimizers_list:
    # Copia nueva: un optimizador ya usado no sirve para otro modelo
    optimizer = base_optimizer.__class__.from_config(base_optimizer.get_config())
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.LSTM(8, input_shape=x_train_uni.shape[-2:]))
    model.add(tf.keras.layers.Dense(1))
    model.compile(loss='mae',
             optimizer=optimizer,
             metrics=['mae'])
  
    optimizer_key = str(type(optimizer).__name__)
    history[optimizer_key] = model.fit(train_univariate, epochs=EPOCHS,
                      steps_per_epoch=EVALUATION_INTERVAL,
                      validation_data=val_univariate, validation_steps=50)
    optimizer_key = str(type(optimizer).__name__)
    results[optimizer_key] = {}
    results[optimizer_key]["loss"] = history[optimizer_key].history['loss'][-1]
    results[optimizer_key]["val_loss"] = history[optimizer_key].history['val_loss'][-1]
```

### 4.3 · Resultados

¿Qué optimizador funciona mejor aquí? ¿Es el mismo de los experimentos anteriores?

```python
import matplotlib.pyplot as plt
import pandas as pd
df = pd.DataFrame(results)
df.plot.bar()
```

```python
import matplotlib.pyplot as plt
import pandas as pd
plt.figure()
plt.xlabel('epoch')
plt.ylabel('Loss')
for optimizer in history:
  hist = pd.DataFrame(history[optimizer].history)
  plt.plot(history[optimizer].epoch, np.array(hist['loss']), 
           label='Train Loss '+optimizer)
  plt.plot(history[optimizer].epoch, np.array(hist['val_loss']),
           label = 'Val loss '+optimizer)
plt.legend()
```
