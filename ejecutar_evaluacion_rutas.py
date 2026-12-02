
import time
from pathlib import Path

import evaluacion_rutas as E

# Configuración del experimento
SEMILLA = 42
PAREJAS_POR_RANGO = 5
REPETICIONES = 3
LIMITE_S = 60

# Carpeta para guardar los resultados
CARPETA = Path(__file__).resolve().parent / "resultados_rutas"
CARPETA.mkdir(exist_ok=True)

inicio = time.perf_counter()

# 1. Seleccionar parejas de vértices
print("\n--- SELECCIÓN DE PAREJAS ---")

parejas = E.elegir_parejas(
    n_por_rango=PAREJAS_POR_RANGO,
    semilla=SEMILLA
)

print(parejas.to_string(index=False))

parejas.to_csv(
    CARPETA / "parejas.csv",
    index=False
)

# Verificar que se seleccionaron las 15 parejas
if len(parejas) != PAREJAS_POR_RANGO * 3:
    raise RuntimeError(
        "No se encontraron todas las parejas necesarias."
    )

print("\nTotal de parejas:", len(parejas))

# 2. Evaluar los siete algoritmos
print("\n--- EVALUACIÓN DE ALGORITMOS ---")

df = E.evaluar(
    parejas,
    repeticiones=REPETICIONES,
    limite_s=LIMITE_S
)

# 3. Guardar los resultados
df.to_csv(
    CARPETA / "resultados_rutas.csv",
    index=False
)

# 4. Generar el resumen
resumen = E.resumen(df)

resumen.to_csv(
    CARPETA / "resumen_rutas.csv",
    index=False
)

print("\n--- RESUMEN DE RESULTADOS ---")
print(resumen.round(6).to_string(index=False))

# 5. Generar gráficas
print("\n--- GENERANDO GRÁFICAS ---")

E.graficar(
    df,
    prefijo=str(CARPETA / "rutas")
)

# 6. Mostrar información final
tiempo_total = time.perf_counter() - inicio

print("\n--- EVALUACIÓN FINALIZADA ---")
print("Parejas evaluadas:", len(parejas))
print("Resultados obtenidos:", len(df))
print(f"Tiempo total: {tiempo_total:.2f} segundos")
print("Archivos guardados en:", CARPETA)
