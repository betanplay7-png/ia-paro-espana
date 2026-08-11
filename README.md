# IA predictiva de paro por provincia (España)

Proyecto de machine learning que estima la **tasa de paro** de una provincia
española a partir de sus características estructurales (nivel de formación,
peso de la industria y los servicios, renta media y edad media).

Es un proyecto didáctico que recorre el ciclo completo de un proyecto de IA:
datos → entrenamiento → evaluación → puesta en producción con una API.

## Qué hace

* **`entrenar.py`** — carga los datos, entrena un modelo (Random Forest),
evalúa su precisión y lo guarda en disco.
* **`api.py`** — expone el modelo entrenado con una API web: le envías las
características de una provincia y te devuelve la tasa de paro estimada.

## Cómo usarlo

Instala las dependencias:

```bash
pip install scikit-learn pandas joblib fastapi uvicorn
```

Entrena el modelo (crea el archivo `modelo\\\_paro.pkl`):

```bash
python entrenar.py
```

Arranca la API:

```bash
uvicorn api:app --reload
```

Abre `http://localhost:8000/docs` en el navegador para probarla con una
interfaz interactiva.

## Datos

El proyecto incluye un pequeño conjunto de datos de ejemplo para poder
ejecutarlo de inmediato. Para usarlo con datos reales, descarga los
indicadores por provincia del [INE](https://www.ine.es) (tasa de paro de
la EPA, renta del Atlas de Distribución de Renta, nivel de formación) y
sustituye el bloque de datos en `entrenar.py` por:

```python
datos = pd.read\\\_csv("datos\\\_ine.csv")
```

## Limitaciones

Es un modelo de aprendizaje. Con pocos datos los resultados son
orientativos, y la predicción económica siempre tiene un techo: hay
factores que ningún dato captura. El objetivo es entender el proceso,
no predecir el futuro con certeza.

## Licencia

Uso libre con fines educativos.



Proyecto en desarrollo por Carles Barberá.

