# Actividad 3.2 - Orquestación Final MLOps: Contenedores, Despliegue y Monitoreo

**Autor:** Jhon Alexis Piracoca Arcos

**Curso:** Seminario de Grado II - Especialización en Ciencia de Datos

**Universidad Santo Tomás - Seccional Tunja** 

---

## De qué va esto

Esta es la actividad que cierra el ciclo de MLOps del seminario. En las entregas anteriores el modelo Random Forest quedó entrenado y registrado en MLflow, y luego se publicó como un servicio de inferencia con FastAPI. El problema era que todo funcionaba **únicamente en el equipo local**: se necesitaban tres terminales abiertas (pipeline, MLflow y FastAPI), una base SQLite local y un entorno virtual instalado a mano. Si se quería replicar el proyecto en otro computador, había que repetir la instalación completa de dependencias.

En esta actividad se dio el salto a una **arquitectura basada en contenedores**:

- **Dockerfile**: empaqueta la API de FastAPI junto con todas sus dependencias en una imagen.
- **docker-compose.yml**: orquesta dos servicios que trabajan juntos dentro de una red interna:
  - La **API de predicción** (puerto 8000) 
  - El **servidor de MLflow UI** (puerto 5000), que persiste y muestra los experimentos.
- **Logs estructurados**: la API registra cada predicción solicitada junto con la versión (RUN_ID) del modelo utilizado.
- **Endpoint `/model-info`**: permite consultar los metadatos del modelo (accuracy, fecha de entrenamiento y RUN_ID).

Con esto, el proyecto se levanta con un solo comando (`docker compose up --build`) y se puede reproducir en cualquier equipo que tenga Docker instalado, sin depender del sistema operativo ni de configuraciones manuales.

---

## Arquitectura del ecosistema

El ecosistema está compuesto por dos servicios que se comunican entre sí a través de la red interna que Docker Compose crea automáticamente:

```text
                      RED INTERNA DE DOCKER COMPOSE
┌──────────────────────────────┐        ┌──────────────────────────────┐
│        SERVICIO API          │        │        SERVICIO MLFLOW       │
│        (contenedor)          │        │        (contenedor)          │
│                              │        │                              │
│  FastAPI                     │  ────► │  MLflow Server               │
│  app.py                      │        │  Backend: sqlite:///mlflow.db│
│  Puerto interno 8000         │        │  Puerto interno 5000         │
│                              │        │                              │
│  MLFLOW_TRACKING_URI =       │        │  Volúmenes:                  │
│  http://mlflow:5000          │        │  ./mlflow.db y ./mlartifacts │
└───────────────┬──────────────┘        └───────────────┬──────────────┘
                │                                       │
                ▼                                       ▼
     http://localhost:8000                   http://localhost:5000
    (accesible desde Windows)            (MLflow UI en el navegador)
```

Puntos clave de la arquitectura:

- **Comunicación entre contenedores**: dentro de Docker, FastAPI encuentra a MLflow usando el **nombre del servicio** `mlflow` como dirección DNS interna: `http://mlflow:5000`. No usa `localhost` porque cada contenedor tiene su propia red.
- **Puertos**: `8000` para la API y `5000` para MLflow. Ambos quedan expuestos a Windows, por lo que se pueden abrir en el navegador con `localhost`.
- **Persistencia**: los volúmenes `./mlflow.db` y `./mlartifacts` mantienen la base de datos de experimentos y los artefactos de los modelos **fuera del contenedor**. Si se detiene o borra el contenedor, los experimentos no se pierden.
- **Healthcheck**: el servicio `mlflow` tiene un chequeo de salud propio. La API espera a que MLflow esté sano (`condition: service_healthy`) antes de arrancar, para no fallar al cargar el modelo.

---

## Requisitos previos

El único requisito del sistema es tener **Docker Desktop** instalado y en ejecución.

- Descarga: https://www.docker.com/products/docker-desktop/
- Instalación en Windows: https://docs.docker.com/desktop/setup/install/windows-install/

Para verificar que Docker está listo, abrir una terminal y ejecutar:

```powershell
docker --version
```

```powershell
docker compose version
```

Resultado esperado:

```text
Docker version 29.6.1, build ...
Docker Compose version v5.3.0
```

> El pipeline de entrenamiento se ejecuta contra el servidor MLflow del contenedor, por lo que también se necesita un entorno Python con las dependencias del proyecto (para reentrenar el modelo). Esto se explica en el paso a paso.

---

## Estructura del proyecto

```
Actividad 3.2 - Orquestación Final MLOps - Contenedores, Despliegue y Monitoreo
├── app.py                 # API FastAPI: carga el modelo, valida, predice y loguea
├── run_pipeline.py        # Orquesta TODO el pipeline en un solo comando
├── data_contract.json     # Contrato de datos con los rangos de cada variable
├── requirements.txt       # Dependencias del proyecto
├── Dockerfile             # Construye la imagen de la API
├── docker-compose.yml     # Orquesta los servicios mlflow y api
├── .dockerignore          # Filtra archivos que no entran a la imagen
├── .env                   # Configuración: MLFLOW_RUN_ID
├── data/
│   └── processed/         # train.csv y test.csv generados por prepare.py
├── models/
│   └── model.pkl          # Mejor modelo guardado localmente por train.py
├── src/
│   ├── prepare.py         # Paso 1: preparación y limpieza de los datos
│   ├── validate_data.py   # Paso 2: validación contra el contrato de calidad
│   └── train.py           # Paso 3: entrenamiento y registro en MLflow (experimento Docker)
├── tests/
│   └── test_model.py      # Paso 4: pruebas unitarias del modelo
├── mlflow.db              # Base de datos de MLflow (persistida por el contenedor)
├── mlartifacts/           # Artefactos de los modelos (persistidos por el contenedor)
├── capturas/              # Evidencias del despliegue
└── README.md              # Este archivo
```

---

## Paso a paso del despliegue

El proceso completo se puede dividir en cuatro momentos: verificar Docker, levantar el servidor MLflow, reentrenar el modelo apuntando al contenedor y levantar todo el ecosistema.

### Verificar Docker

Como se mostró en los requisitos, confirmar con:

```powershell
docker --version
docker compose version
```

### Levantar el servidor MLflow

Primero se levanta únicamente el servicio de MLflow para que la base de datos y los artefactos queden disponibles:

```powershell
docker compose up -d mlflow
```

El contenedor `iris-mlflow` queda activo en el puerto 5000:

```text
Container iris-mlflow Started
```

Verificar su estado con:

```powershell
docker compose ps
```

Resultado esperado:

```text
NAME          IMAGE                          COMMAND                  SERVICE   STATUS                  PORTS
iris-mlflow   ghcr.io/mlflow/mlflow:latest   "mlflow server --hos…"   mlflow     Up (healthy)           0.0.0.0:5000->5000/tcp
```

### Reentrenar el modelo contra el contenedor

El `src/train.py` lee la ubicación de MLflow desde la variable de entorno `MLFLOW_TRACKING_URI`. En lugar de apuntar al SQLite local, se apunta al servidor que acaba de levantarse en el contenedor:

```powershell
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"
python run_pipeline.py
```

Este comando ejecuta las cuatro etapas del pipeline: preparación → validación → entrenamiento y registro en MLflow → pruebas automatizadas. Al final, `train.py` imprime el nuevo **RUN_ID**:

```text
Accuracy: 0.9000
F1-score: 0.8997

MLflow Run ID: a079bf27047c4a6baa1b070c006cf728
Model URI para FastAPI: runs:/a079bf27047c4a6baa1b070c006cf728/iris_model
```

> **Nota para Windows:** si la consola muestra un error de codificación al finalizar el entrenamiento, ejecutar antes `$env:PYTHONIOENCODING = "utf-8"`. Es un detalle de la consola de Windows, no del pipeline.

El run queda registrado en la base de datos del contenedor (persistida en `./mlflow.db` y `./mlartifacts`), con el experimento `Proyecto_Final_Grado_Docker`.

### Configurar el RUN_ID en `.env`

El archivo `.env` guarda el RUN_ID que usará la API. Copiar el RUN_ID generado en el paso anterior:

```
MLFLOW_RUN_ID=a079bf27047c4a6baa1b070c006cf728
```

`docker-compose.yml` lee este valor con `${MLFLOW_RUN_ID}` y se lo pasa a la API como variable de entorno. Así, si se reentrena el modelo en el futuro, basta con actualizar este archivo sin tocar el código.

### Levantar todo el ecosistema

Con el RUN_ID configurado, se construye la imagen de la API y se levantan los dos servicios juntos:

```powershell
docker compose up --build
```

Resultado esperado (resumido):

```text
Container iris-mlflow  Healthy
Container iris-api     Started

iris-api | INFO:     Application startup complete.
iris-api | INFO:     Uvicorn running on http://0.0.0.0:8000
```

La API carga el modelo desde MLflow usando el RUN_ID configurado:

```text
Cargando modelo desde MLflow
Tracking URI: http://mlflow:5000
Run ID: a079bf27047c4a6baa1b070c006cf728
Model URI: runs:/a079bf27047c4a6baa1b070c006cf728/iris_model
Modelo cargado correctamente.
```

### Verificar los contenedores activos

En una segunda terminal:

```powershell
docker compose ps
```

Resultado real de la ejecución:

```text   
NAME                IMAGE                         COMMAND            SERVICE         STATUS                     PORTS
iris-api    actividad32-...-api          "uvicorn app:app --h…"    api       Up 16 minutes             0.0.0.0:8000->8000/tcp
iris-mlflow ghcr.io/mlflow/mlflow:latest "mlflow server --hos…"    mlflow    Up 20 minutes (healthy)   0.0.0.0:5000->5000/tcp
```

Ambos contenedores están activos: `iris-mlflow` (healthy) en el puerto 5000 y `iris-api` en el puerto 8000.

### Direcciones del sistema

| Servicio                  | URL                            |
|---------------------------|--------------------------------|
| MLflow UI                 | http://localhost:5000          |
| API FastAPI               | http://localhost:8000          |
| Documentación Swagger     | http://localhost:8000/docs     |
| Endpoint `/health`        | http://localhost:8000/health   |
| Endpoint `/model-info`    | http://localhost:8000/model-info|
| Endpoint `/predict`       | http://localhost:8000/predict  |

### Comandos útiles de Docker Compose

```powershell
# Construir las imágenes
docker compose build

# Levantar los servicios
docker compose up

# Levantar y reconstruir al mismo tiempo (el más usado)
docker compose up --build

# Dejar los contenedores ejecutándose y recuperar la terminal
docker compose up -d

# Verificar que los contenedores estén activos
docker compose ps

# Ver los logs (todos o por servicio)
docker compose logs
docker compose logs api
docker compose logs mlflow

# Ver los logs en tiempo real
docker compose logs -f

# Entrar dentro de un contenedor para revisar algo
docker compose exec api sh
docker compose exec mlflow sh

# Detener todo
docker compose down

# Detener y eliminar los volúmenes
docker compose down -v
```

La secuencia más usada para volver a desplegar tras un cambio es:

```powershell
docker compose down
docker compose up --build
```

---

## Logs estructurados y monitoreo

La API genera **logs estructurados** en formato JSON para cada predicción solicitada. Esto permite hacer seguimiento y trazabilidad del sistema: se sabe exactamente qué se predijo, con qué confianza, qué versión del modelo se usó y cuánto tardó.

Al enviar las peticiones a `/predict`, los logs de la API (`docker compose logs api`) muestran algo como:

```json
{"event": "prediction", "timestamp": "2026-08-15T20:19:21.537329+00:00", "prediction": "setosa", "class_id": 0, "confidence": 1.0, "model_run_id": "a079bf27047c4a6baa1b070c006cf728", "process_time_ms": 9.799}
```

Cada campo aporta información:

| Campo            | Descripción                                            |
|------------------|--------------------------------------------------------|
| `event`          | Tipo de evento (`prediction`).                          |
| `timestamp`      | Fecha y hora (UTC) en que se hizo la predicción.        |
| `prediction`     | Especie predicha (setosa, versicolor, virginica).       |
| `class_id`       | Código numérico de la clase.                            |
| `confidence`     | Probabilidad de la clase ganadora.                      |
| `model_run_id`   | RUN_ID del modelo utilizado (versión).                  |
| `process_time_ms`| Tiempo de procesamiento interno de la inferencia.       |

Para verlos en tiempo real mientras se prueba la API, ejecutar:

```powershell
docker compose logs -f api
```

---

## Endpoint `/model-info`

El endpoint `GET /model-info` consulta los metadatos del modelo registrado en MLflow: accuracy, fecha de entrenamiento y RUN_ID.

```powershell
curl.exe http://localhost:8000/model-info
```

Respuesta real de la ejecución:

```json
{
  "model_name": "iris_model",
  "algorithm": "RandomForestClassifier",
  "accuracy": 0.9,
  "training_date": "2026-08-15T20:01:08.489000+00:00",
  "run_id": "a079bf27047c4a6baa1b070c006cf728"
}
```

| Campo            | Descripción                                             |
|------------------|---------------------------------------------------------|
| `model_name`     | Nombre del artefacto del modelo en MLflow.              |
| `algorithm`      | Algoritmo de entrenamiento (RandomForestClassifier).    |
| `accuracy`       | Precisión obtenida en el conjunto de prueba (0.9).      |
| `training_date`  | Fecha de entrenamiento en formato ISO 8601 (UTC).       |
| `run_id`         | Identificador único del experimento en MLflow.          |

Este endpoint es útil para **monitoreo y gobernanza**: permite verificar qué versión del modelo está en producción, cuándo se entrenó y con qué desempeño, sin entrar a MLflow.

---

## Pruebas de funcionamiento

Se realizaron **6 peticiones válidas** (las tres especies) y **5 peticiones inválidas** (rompiendo reglas del contrato a propósito) contra la API desplegada en el contenedor.

### Peticiones válidas (HTTP 200)

| #  | Entrada (sepal_l, sepal_w, petal_l, petal_w) | Predicción | Class ID | Confidence | process_time_ms |
|----|-----------------------------------------------|------------|----------|------------|----------------:|
| 1  | 5.1, 3.5, 1.4, 0.2                            | setosa     | 0        | 1.0        | 9.799           |
| 2  | 6.0, 2.9, 4.5, 1.5                            | versicolor | 1        | 0.98       | 9.780           |
| 3  | 6.7, 3.1, 5.6, 2.4                            | virginica  | 2        | 1.0        | 9.026           |
| 4  | 4.9, 3.0, 1.4, 0.2                            | setosa     | 0        | 1.0        | 8.407           |
| 5  | 5.8, 2.7, 4.1, 1.0                            | versicolor | 1        | 1.0        | 9.051           |
| 6  | 7.2, 3.2, 6.0, 1.8                            | virginica  | 2        | 0.99       | 9.280           |

Las tres especies se clasifican correctamente, confirmando que la API dentro del contenedor carga el modelo de MLflow y predice igual que en las entregas anteriores.

### Peticiones inválidas (HTTP 422)

| #  | Error enviado                       | Respuesta de Pydantic                                             |
|----|-------------------------------------|-------------------------------------------------------------------|
| 7  | `sepal_length: "cinco"`             | `float_type`: Input should be a valid number                      |
| 8  | `sepal_length: null`                | `float_type`: Input should be a valid number                      |
| 9  | Falta `petal_length`                | `missing`: Field required                                         |
| 10 | `sepal_length: -3.2`                | `greater_than_equal`: Input should be >= 4                        |
| 11 | Campo extra `extra: 99`             | `extra_forbidden`: Extra inputs are not permitted                 |

La validación con Pydantic rechaza las peticiones **antes de llamar al modelo**, devolviendo el detalle exacto del campo y la regla que falló.

La documentación interactiva de la API (Swagger UI) está disponible en `http://localhost:8000/docs`, donde se pueden probar los endpoints desde el navegador:

![Swagger UI](capturas/swagger.png)

---

## MLflow UI integrada

El servidor de MLflow corre dentro del contenedor `iris-mlflow` y se visualiza en el navegador:

```text
http://localhost:5000
```

Ahí se encuentra el experimento **`Proyecto_Final_Grado_Docker`** con los runs registrados durante el reentrenamiento. Para cada run, MLflow muestra:

- **Parámetros**: algorithm, n_estimators, random_state, test_size, training_records, test_records, number_of_features.
- **Métricas**: accuracy (0.9000) y f1_score (0.8997).
- **Artefactos**: el modelo `iris_model` (con su firma, ejemplo de entrada y ambiente de ejecución) y el RUN_ID.

![MLflow UI](capturas/mlflow2.png)

El run que usa la API es `a079bf27047c4a6baa1b070c006cf728` (el que está en `.env`). De esta forma, la trazabilidad queda completa: el experimento se visualiza y persiste dentro del ecosistema de contenedores.

---

## Reflexión analítica: ética, reproducibilidad y gobernanza

El Capítulo 1 del libro aborda tres principios que sostienen un proyecto de ciencia de datos serio: la **ética**, la **reproducibilidad** y la **gobernanza** de modelos y datos. Esta arquitectura basada en contenedores los materializa de forma concreta, y quiero explicarlo con mis propias palabras.

### Reproducibilidad

Lo primero que cambió fue la manera de "llevar" el proyecto. Antes, para que alguien más ejecutara esta API necesitaba tener Python, FastAPI, Uvicorn, MLflow, Scikit-Learn, Pandas y Pydantic instalados exactamente como yo los tenía, además de la base SQLite local. Era una cadena de dependencias frágil: cualquier diferencia de versión podía romper todo. Con Docker, el código, las dependencias y la configuración quedan empaquetados en una imagen. Cualquier persona, en cualquier equipo con Docker, ejecuta `docker compose up --build` y obtiene el mismo sistema funcionando. Eso es reproducibilidad real: el resultado no depende de la máquina donde se corre.

### Gobernanza de modelos

La gobernanza se refiere a tener control sobre qué modelo está en producción, con qué datos se entrenó y qué decisiones se tomaron. Aquí juegan dos piezas clave. Primero, MLflow corre dentro del ecosistema y persiste su base de datos y sus artefactos en volúmenes, de modo que el historial de experimentos no se pierde. Segundo, el endpoint `/model-info` expone los metadatos del modelo: accuracy, fecha de entrenamiento y RUN_ID. Con eso, cualquier persona puede consultar la versión exacta del modelo que está sirviendo la API. Y los logs estructurados registran cada predicción con el `model_run_id`, lo que permite rastrear de qué entrenamiento salió cada respuesta. Es una trazabilidad completa: de la predicción puedo llegar al run, y del run a los datos y a los parámetros.

### Ética

La ética aparece de dos maneras. La primera es la transparencia: los logs y los metadatos hacen que el sistema sea auditable. Si alguien pregunta "¿qué modelo respondió esta predicción?", hay una respuesta verificable, no una caja negra. La segunda es la protección de la calidad de los datos. El contrato de datos (`data_contract.json`) y la validación con Pydantic garantizan que solo entren al modelo peticiones válidas, con los rangos permitidos; el pipeline, por su parte, valida la calidad antes de entrenar. Una arquitectura así no altera los datos ni deja entrar datos sucios, lo que reduce el riesgo de tomar decisiones equivocadas a partir de predicciones mal alimentadas. Además, la imagen de Docker se construye con un `.dockerignore` que excluye entornos virtuales, bases de datos y artefactos innecesarios: el resultado es una imagen más pequeña y limpia, lo que también es una práctica responsable desde el punto de vista técnico y de seguridad.

En resumen, la orquestación en contenedores no es solo una mejora técnica: es la forma de garantizar que el proyecto se puede **replicar** (reproducibilidad), **controlar y auditar** (gobernanza) y **operar con transparencia y calidad de datos** (ética). Lo que antes dependía de un solo equipo y de configuraciones manuales, ahora es un sistema reproducible, trazable y verificable, que es exactamente lo que se espera de una solución de ciencia de datos responsable.

---

## Análisis: antes y después

La siguiente comparativa resume lo que cambió con esta arquitectura:

| Aspecto                | Antes (actividad 3.1)                                  | Después (actividad 3.2)                                    |
|------------------------|--------------------------------------------------------|------------------------------------------------------------|
| Ejecución              | Tres terminales: pipeline, MLflow y FastAPI            | Un solo comando: `docker compose up --build`               |
| Base de datos          | SQLite local (`sqlite:///mlflow.db`)                   | Servidor MLflow en contenedor (`http://mlflow:5000`)       |
| Dependencias           | Instaladas a mano en un entorno virtual                | Empaquetadas en la imagen con el `Dockerfile`              |
| Reproducibilidad       | Depende del sistema operativo y de la configuración    | Cualquier equipo con Docker la replica igual               |
| Monitoreo              | Solo `/health`                                         | `/health` + logs estructurados por predicción + `/model-info` |
| Trazabilidad           | El RUN_ID estaba en el código                          | El RUN_ID vive en `.env` y se expone en logs y metadatos   |
| Persistencia           | Base local sujeta a borrado accidental                 | Volúmenes `mlflow.db` y `mlartifacts` persistentes         |

### Análisis de tiempos de respuesta

Las predicciones dentro del contenedor respondieron entre **8 y 10 ms** de tiempo interno (`process_time_ms`), con una excepción de ~64 ms en la primera petición, que corresponde a la carga inicial en memoria. El modelo se carga una sola vez al arrancar la API (con `lifespan`), por lo que las peticiones siguientes son rápidas y estables. Estos tiempos son perfectamente compatibles con un entorno de producción: la API no lee el modelo desde disco en cada solicitud.

### Análisis de la imagen

El `.dockerignore` excluye de la imagen los entornos virtuales, la base de datos, los artefactos, los datos y los modelos locales. La imagen de la API solo contiene el código (`app.py`), las dependencias y la configuración mínima. Esto produce una imagen **pequeña, rápida de construir y segura**, porque no se copian archivos sensibles ni innecesarios al contenedor.

---

## Para cerrar

Con esta actividad el proyecto llegó al final del ciclo MLOps:

```text
Pipeline reproducible (actividades 1.1 y 2.1)
            ↓
Modelo registrado en MLflow con trazabilidad (RUN_ID)
            ↓
API de inferencia con FastAPI (actividad 3.1)
            ↓
Orquestación en contenedores: API + MLflow UI
            ↓
Logs estructurados, /model-info y monitoreo
            ↓
Despliegue reproducible con un solo comando
```

El valor de haber llevado todo a contenedores no es solo técnico. Es que ahora el sistema se puede replicar en cualquier equipo, los experimentos quedan persistidos y visibles en MLflow, cada predicción deja una traza con la versión del modelo, y todo el ecosistema se levanta con un solo comando. En otras palabras: el modelo dejó de ser un prototipo que solo funcionaba en el computador de su autor y pasó a ser una solución reproducible, gobernada y auditable, lista para un contexto real.
