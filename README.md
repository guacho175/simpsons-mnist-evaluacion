# Simpsons-MNIST · Evaluación 1

**Comparación de dos redes densas para clasificar diez personajes de Los Simpson.** Proyecto académico de Christian Galíndez, con imágenes RGB de 28 × 28 píxeles.

**[Probar el comparador web](https://simpsons.galindezdev.lat/)** · **[Abrir el notebook en Colab](https://colab.research.google.com/github/guacho175/simpsons-mnist-evaluacion/blob/main/EVA1_Simpsons_MNIST.ipynb)**

![Captura del comparador web con sus diez ejemplos y el control de carga de imágenes](site/evidencias/interfaz-web.png)

La demo ejecuta ambos modelos en el navegador. Puedes probar diez [ejemplos RGB de 28 × 28](site/ejemplos/), uno por personaje, o subir tu propia imagen JPG, PNG o WebP. El comparador muestra cuánto midió la imagen original, la vista previa de 28 × 28 y las tres clases con mayor puntaje de cada red. Las imágenes elegidas se quedan en el dispositivo.

La siguiente captura registra ambos modelos ejecutados sobre un ejemplo de Bart del conjunto de prueba.

![Predicciones de ambas redes sobre un mismo ejemplo del conjunto de prueba](site/evidencias/comparacion-en-ejecucion.png)

## Resultados del experimento

El [conjunto de datos original](https://github.com/alvarobartt/simpsons-mnist) contiene 10.000 imágenes. Se usaron 6.400 para entrenamiento, 1.600 para validación y 2.000 para prueba. Las redes compartieron el preprocesamiento, el optimizador y las 15 épocas. El experimento cambió el ancho de la capa oculta.

| Red | Neuronas ocultas | Parámetros | Exactitud en prueba | Pérdida en prueba |
| --- | ---: | ---: | ---: | ---: |
| Modelo A | 64 | 151.242 | 38,70 % | 1,7758 |
| Modelo B | 128 | 302.474 | **45,65 %** | 1,6085 |

El modelo B obtuvo **6,95 puntos porcentuales** más de exactitud. En cinco ejemplos de la demostración académica acertó dos. La matriz muestra las confusiones entre las diez clases del conjunto completo de prueba.

![Matriz de confusión del modelo B para las diez clases de Simpsons-MNIST](site/evidencias/matriz-confusion.png)

<details>
<summary>Curvas originales de entrenamiento y validación</summary>

**Modelo A · 64 neuronas**

![Curvas de exactitud y pérdida para entrenamiento y validación del modelo A](site/evidencias/curvas-64.png)

**Modelo B · 128 neuronas**

![Curvas de exactitud y pérdida para entrenamiento y validación del modelo B](site/evidencias/curvas-128.png)

[Descargar la tabla de resultados en CSV](site/evidencias/comparacion-modelos.csv)

</details>

## Reproducir el trabajo

1. Abre el [notebook](EVA1_Simpsons_MNIST.ipynb) en Colab y ejecuta las celdas. El notebook descarga los datos, entrena las redes y exporta modelos y evidencias.
2. Para abrir el comparador local con los modelos incluidos, ejecuta `python -m http.server 8000 --bind 127.0.0.1 --directory site` y visita [localhost:8000](http://127.0.0.1:8000/).
3. Los [pesos Keras originales](modelos/keras/) también están versionados, fuera del sitio público. Para volver a exportarlos, instala TensorFlow 2.21.0, tf2onnx 1.17.0, ONNX 1.23.2 y ONNX Runtime 1.32.0 en Python 3.12. Ejecuta `python scripts/exportar_modelos.py modelos/keras site/modelos`. El exportador comprueba las salidas contra Keras.

Para ejecutar el notebook sin Colab, prepara su dataset local en `data/simpsons-mnist-master/` e instala el entorno de entrenamiento con TensorFlow, NumPy, pandas, Matplotlib, Seaborn, Pillow, scikit-learn, nbformat, nbclient e ipykernel. Desde la raíz puedes ejecutar `python scripts/ejecutar_notebook.py artifacts/EVA1_Simpsons_MNIST_EJECUTADO.ipynb`. El script guarda el resultado en la ruta indicada y conserva las salidas parciales si una celda falla.

El navegador admite archivos de hasta 10 MB y 24 megapíxeles. Ajusta la imagen a 28 × 28 píxeles y convierte la entrada a RGB normalizado a `[0, 1]`. El comparador usa Canvas para ajustar la imagen, por lo que el remuestreo puede variar levemente respecto de Pillow. Cloudflare sirve los archivos estáticos y ONNX Runtime Web ejecuta la inferencia localmente. El runtime conserva su [licencia MIT](site/runtime/LICENSE) y [avisos de terceros](site/runtime/ThirdPartyNotices.txt).

Demostración académica independiente, sin afiliación con los titulares de Los Simpson.
