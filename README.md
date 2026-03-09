Este proyecto implementa un pipeline completo de MLOps para la detección de diabetes utilizando el PIMA Indians Diabetes Dataset. El objetivo es entrenar distintos modelos de Machine Learning, registrar los mejores en MLflow, desplegar el modelo final mediante una API y evaluar su rendimiento utilizando el conjunto de test.
pima-diabetes-mlops/
│
├── diabetes.csv
├── train_and_register.py
├── smoke_test_api.py
├── test_api_metrics.py
├── requirements.txt
├── README.md
├── outputs/
│   ├── model_comparison.csv
│   ├── registered_models.json
│   └── final_test_metrics.json
└── mlruns/
Se utiliza el dataset PIMA Indians Diabetes Dataset, que contiene variables clínicas utilizadas para predecir la presencia de diabetes.

Variables principales:

Pregnancies

Glucose

BloodPressure

SkinThickness

Insulin

BMI

DiabetesPedigreeFunction

Age

Outcome

1 → Diabetes

0 → No diabetes

El dataset se divide mediante partición estratificada para mantener la proporción de clases:

Dataset	Porcentaje
Training	70%
Validation	20%
Test	10%
Modelos evaluados

Se han probado diferentes algoritmos de clasificación:

Logistic Regression

Random Forest

K-Nearest Neighbors

Para cada modelo se evaluaron distintas combinaciones de hiperparámetros.

Los resultados de cada experimento se registran en MLflow, incluyendo:

parámetros del modelo

métricas de validación

métricas de test

Criterio de selección del modelo

En un contexto médico, la métrica más relevante es Recall (sensibilidad).

Minimizar falsos negativos es fundamental porque clasificar a un paciente con diabetes como sano puede retrasar el diagnóstico y tratamiento.

Por esta razón, el orden de prioridad de métricas utilizado fue:

Recall

F1 Score

Precision

Accuracy

Registro de modelos con MLflow

Los modelos se registran utilizando MLflow Model Registry, lo que permite:

trazabilidad experimental

comparación entre modelos

versionado de modelos

despliegue sencillo mediante API

MLflow almacena:

parámetros

métricas

artefactos del modelo

versiones registradas

Entrenamiento del modelo

Ejecutar:

python train_and_register.py

Este script:

divide el dataset

entrena varios modelos

calcula métricas

registra los mejores modelos en MLflow

MLflow UI

Para visualizar los experimentos:

mlflow ui --backend-store-uri ./mlruns --port 5000

Abrir en el navegador:

http://localhost:5000

Aquí se pueden ver:

experimentos

runs

métricas

modelos registrados

Servir el modelo mediante API

Primero definir la ubicación del registro:

export MLFLOW_TRACKING_URI="file:./mlruns"

Luego levantar la API:

mlflow models serve -m "models:/PimaDiabetesClassifier/1" -p 5001 --no-conda

El endpoint de inferencia es:

POST /invocations
Ejemplo de predicción

Ejemplo de llamada a la API:

curl -X POST http://127.0.0.1:5001/invocations \
-H "Content-Type: application/json" \
-d '{
  "dataframe_split": {
    "columns": ["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigreeFunction","Age"],
    "data": [[6,148,72,35,0,33.6,0.627,50]]
  }
}'

Respuesta esperada:

{
 "predictions": [1]
}
Evaluación del modelo vía API

Para calcular las métricas finales sobre el dataset de test utilizando el endpoint de inferencia:

python test_api_metrics.py

Este script:

envía el dataset de test al endpoint /invocations

obtiene las predicciones

calcula métricas finales

Métricas evaluadas:

Accuracy

Precision

Recall

F1 Score

Confusion Matrix
