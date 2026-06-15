"""
==========================================================================
PASO 6 — EXPONER EL MODELO CON UNA API
--------------------------------------------------------------------------
Carga el modelo entrenado y crea un servidor web. Le mandas las
características de una provincia y te devuelve la tasa de paro estimada.

ARRANCAR:   uvicorn api:app --reload
PROBAR:     abre http://localhost:8000/docs en el navegador
==========================================================================
"""

from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI(title="IA Paro España", description="Estima la tasa de paro de una provincia")

# Cargamos el modelo UNA sola vez, al arrancar (no en cada petición)
modelo, caracteristicas = joblib.load("modelo_paro.pkl")


# Definimos qué datos espera recibir la API (con validación automática)
class Provincia(BaseModel):
    pct_estudios_superiores: float
    pct_industria: float
    pct_servicios: float
    renta_media_miles: float
    edad_media: float


@app.get("/")
def inicio():
    return {"mensaje": "API de prediccion de paro. Ve a /docs para probarla."}


@app.post("/predecir")
def predecir(provincia: Provincia):
    # Construimos la entrada en el MISMO orden que las características del modelo
    entrada = [[
        provincia.pct_estudios_superiores,
        provincia.pct_industria,
        provincia.pct_servicios,
        provincia.renta_media_miles,
        provincia.edad_media,
    ]]
    estimacion = modelo.predict(entrada)[0]
    return {
        "tasa_paro_estimada": round(float(estimacion), 1),
        "unidad": "porcentaje"
    }
