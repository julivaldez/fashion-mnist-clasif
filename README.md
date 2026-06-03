# Clasificación de imágenes Fashion-MNIST

Trabajo práctico realizado para la materia Laboratorio de Datos de la Licenciatura en Ciencia de Datos (UBA).

## Integrantes

- Julieta Sol Valdez
- Pedro Vicente
- Gaspar Urrutia

## Objetivo

Analizar el dataset Fashion-MNIST y desarrollar modelos de aprendizaje supervisado capaces de clasificar prendas de vestir a partir de imágenes en escala de grises.

## Dataset

Se utilizó el dataset Fashion-MNIST, compuesto por imágenes de prendas de ropa representadas mediante 784 píxeles (28x28) y una etiqueta asociada a una de las 10 clases posibles.

El archivo original no se incluye en este repositorio debido a su tamaño.

## Análisis realizado

Durante el trabajo se llevaron a cabo las siguientes tareas:

- Análisis exploratorio de los datos.
- Estudio de la varianza de los píxeles.
- Comparación de similitud entre distintas clases de prendas.
- Clasificación binaria entre remeras y bolsos utilizando KNN.
- Comparación de modelos con diferentes conjuntos de atributos y valores de k.
- Clasificación multiclase mediante árboles de decisión.
- Selección de modelos utilizando validación cruzada.

## Resultados

- Se obtuvieron modelos KNN con niveles de exactitud superiores al 90% para la clasificación binaria.
- Se entrenaron árboles de decisión para clasificación multiclase alcanzando aproximadamente un 81% de exactitud.
- Se analizaron matrices de confusión y métricas de desempeño para interpretar los resultados obtenidos.

## Tecnologías utilizadas

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-Learn

## Archivos del repositorio

- `TP-02-JPG.py`: código principal utilizado para el análisis y entrenamiento de los modelos.
- `Tp2_Labo_de_Datos_JPG.pdf`: informe completo del trabajo.
- `README.md`: descripción general del proyecto.
