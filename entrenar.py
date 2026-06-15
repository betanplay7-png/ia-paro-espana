"""
==========================================================================
PROYECTO: IA predictiva de economía con datos de España
OBJETIVO: predecir la tasa de paro de una provincia a partir de
          sus características estructurales.
ETAPA:    entrenamiento del modelo (Pasos 2 a 5)
==========================================================================

Cómo funciona, en una frase: le mostramos al modelo varias provincias
con sus características y su paro real, y aprende la relación para poder
estimar el paro de una provincia que no ha visto.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib


# ==========================================================================
# PASO 2 — LOS DATOS
# --------------------------------------------------------------------------
# Datos de ejemplo realistas (basados en órdenes de magnitud reales del INE)
# para que puedas ejecutar el proyecto YA. Más abajo te explico cómo
# sustituir esto por el CSV real del INE.
#
# Columnas:
#   - pct_estudios_superiores: % de población con estudios superiores
#   - pct_industria: % del empleo en el sector industrial
#   - pct_servicios: % del empleo en el sector servicios
#   - renta_media_miles: renta media por hogar, en miles de euros
#   - edad_media: edad media de la población
#   - tasa_paro: LO QUE QUEREMOS PREDECIR (%)
# ==========================================================================

datos = pd.DataFrame([
    # provincia        sup   ind   serv  renta  edad  PARO
    {"prov": "Madrid",       "pct_estudios_superiores": 42, "pct_industria": 8,  "pct_servicios": 85, "renta_media_miles": 38, "edad_media": 43, "tasa_paro": 10.2},
    {"prov": "Barcelona",    "pct_estudios_superiores": 38, "pct_industria": 18, "pct_servicios": 75, "renta_media_miles": 35, "edad_media": 43, "tasa_paro": 9.8},
    {"prov": "Cadiz",        "pct_estudios_superiores": 22, "pct_industria": 12, "pct_servicios": 78, "renta_media_miles": 22, "edad_media": 42, "tasa_paro": 22.5},
    {"prov": "Sevilla",      "pct_estudios_superiores": 28, "pct_industria": 10, "pct_servicios": 80, "renta_media_miles": 25, "edad_media": 42, "tasa_paro": 18.3},
    {"prov": "Vizcaya",      "pct_estudios_superiores": 40, "pct_industria": 24, "pct_servicios": 70, "renta_media_miles": 36, "edad_media": 45, "tasa_paro": 9.1},
    {"prov": "Guipuzcoa",    "pct_estudios_superiores": 41, "pct_industria": 28, "pct_servicios": 67, "renta_media_miles": 37, "edad_media": 45, "tasa_paro": 8.4},
    {"prov": "Valencia",     "pct_estudios_superiores": 31, "pct_industria": 16, "pct_servicios": 76, "renta_media_miles": 28, "edad_media": 43, "tasa_paro": 13.7},
    {"prov": "Malaga",       "pct_estudios_superiores": 29, "pct_industria": 7,  "pct_servicios": 86, "renta_media_miles": 24, "edad_media": 42, "tasa_paro": 17.9},
    {"prov": "Asturias",     "pct_estudios_superiores": 34, "pct_industria": 18, "pct_servicios": 75, "renta_media_miles": 29, "edad_media": 48, "tasa_paro": 12.5},
    {"prov": "Navarra",      "pct_estudios_superiores": 39, "pct_industria": 27, "pct_servicios": 68, "renta_media_miles": 35, "edad_media": 44, "tasa_paro": 8.9},
    {"prov": "Badajoz",      "pct_estudios_superiores": 23, "pct_industria": 9,  "pct_servicios": 79, "renta_media_miles": 21, "edad_media": 43, "tasa_paro": 20.8},
    {"prov": "Coruna",       "pct_estudios_superiores": 33, "pct_industria": 15, "pct_servicios": 77, "renta_media_miles": 27, "edad_media": 47, "tasa_paro": 12.1},
    {"prov": "Zaragoza",     "pct_estudios_superiores": 36, "pct_industria": 20, "pct_servicios": 73, "renta_media_miles": 31, "edad_media": 44, "tasa_paro": 10.9},
    {"prov": "Murcia",       "pct_estudios_superiores": 26, "pct_industria": 14, "pct_servicios": 75, "renta_media_miles": 24, "edad_media": 40, "tasa_paro": 15.2},
    {"prov": "Granada",      "pct_estudios_superiores": 30, "pct_industria": 8,  "pct_servicios": 84, "renta_media_miles": 23, "edad_media": 41, "tasa_paro": 19.4},
    {"prov": "Valladolid",   "pct_estudios_superiores": 37, "pct_industria": 19, "pct_servicios": 74, "renta_media_miles": 30, "edad_media": 45, "tasa_paro": 11.3},
    {"prov": "Alicante",     "pct_estudios_superiores": 27, "pct_industria": 13, "pct_servicios": 80, "renta_media_miles": 25, "edad_media": 43, "tasa_paro": 15.8},
    {"prov": "Cordoba",      "pct_estudios_superiores": 25, "pct_industria": 9,  "pct_servicios": 81, "renta_media_miles": 22, "edad_media": 43, "tasa_paro": 20.1},
])

print(f"Cargadas {len(datos)} provincias.\n")


# ==========================================================================
# PASO 3 — EXPLORAR LOS DATOS (entender antes de modelar)
# --------------------------------------------------------------------------
# Mirar qué características se relacionan más con el paro. La correlación
# va de -1 a 1: cerca de 1 = suben juntas; cerca de -1 = una sube, la otra
# baja; cerca de 0 = sin relación lineal.
# ==========================================================================

caracteristicas = ["pct_estudios_superiores", "pct_industria",
                   "pct_servicios", "renta_media_miles", "edad_media"]

print("Correlación de cada característica con la tasa de paro:")
for c in caracteristicas:
    correlacion = datos[c].corr(datos["tasa_paro"])
    print(f"  {c:28s}: {correlacion:+.2f}")
print()


# ==========================================================================
# PASO 4 — ENTRENAR EL MODELO
# --------------------------------------------------------------------------
# X = las características (lo que el modelo mira)
# y = la tasa de paro (lo que queremos predecir)
# Separamos en entrenamiento (aprende) y prueba (comprobamos con datos
# que NO ha visto, que es la única forma honesta de evaluar).
# ==========================================================================

X = datos[caracteristicas]
y = datos["tasa_paro"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

modelo = RandomForestRegressor(n_estimators=200, random_state=42)
modelo.fit(X_train, y_train)
print("Modelo entrenado.\n")


# ==========================================================================
# PASO 5 — EVALUAR
# --------------------------------------------------------------------------
# MAE (error absoluto medio): en promedio, ¿por cuántos puntos de paro
#      nos equivocamos? Cuanto más bajo, mejor.
# R²:  qué parte de la variación del paro explica el modelo (0 a 1).
#      OJO: con tan pocos datos estos números son orientativos.
# ==========================================================================

predicciones = modelo.predict(X_test)
mae = mean_absolute_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print("RESULTADOS sobre datos no vistos:")
print(f"  Error medio (MAE): {mae:.2f} puntos de paro")
print(f"  R²: {r2:.2f}")
print()

# Qué características pesan más en las decisiones del modelo
print("Importancia de cada característica para el modelo:")
importancias = sorted(zip(caracteristicas, modelo.feature_importances_),
                     key=lambda x: x[1], reverse=True)
for nombre, peso in importancias:
    print(f"  {nombre:28s}: {peso:.1%}")
print()


# ==========================================================================
# GUARDAR el modelo entrenado para usarlo desde la API
# ==========================================================================

joblib.dump((modelo, caracteristicas), "modelo_paro.pkl")
print("Modelo guardado en modelo_paro.pkl")
print("Ahora puedes arrancar la API con: uvicorn api:app --reload")
