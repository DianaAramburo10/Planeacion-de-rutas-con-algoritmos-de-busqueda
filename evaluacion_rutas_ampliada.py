
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import evaluacion_rutas as E

# CONFIGURACION DEL EXPERIMENTO

SEMILLA = 42
PAREJAS_POR_RANGO = 20
REPETICIONES = 3
LIMITE_S = 60

# Carpeta para los nuevos resultados
CARPETA = (
    Path(__file__).resolve().parent
    / "resultados_rutas_ampliados"
)

CARPETA.mkdir(exist_ok=True)

inicio = time.perf_counter()

# 1. SELECCIONAR LAS PAREJAS# 
print("\nSELECCION DE PAREJAS")

parejas = E.elegir_parejas(
    n_por_rango=PAREJAS_POR_RANGO,
    semilla=SEMILLA
)

print(parejas.to_string(index=False))

# Verificar cantidad de parejas
if len(parejas) != PAREJAS_POR_RANGO * 3:
    raise RuntimeError(
        "No se encontraron todas las parejas necesarias."
    )

# Verificar que no existan parejas duplicadas
if parejas.duplicated(
    subset=["origen", "destino"]
).any():
    raise RuntimeError(
        "Se encontraron parejas duplicadas."
    )

parejas.to_csv(
    CARPETA / "parejas.csv",
    index=False
)

print("\nTotal de parejas:", len(parejas))

print("\nParejas por rango:")
print(parejas.groupby("rango").size())


# 2. EVALUAR LOS SIETE ALGORITMOS

print("\nEVALUACION AMPLIADA")

# Evaluar por pareja para guardar avances y evitar
# perder todos los resultados si se interrumpe la corrida.

resultados = []

for i in range(len(parejas)):

    print(
        f"\nEvaluando pareja {i + 1}/{len(parejas)}",
        flush=True
    )

    pareja_actual = parejas.iloc[[i]]

    resultado = E.evaluar(
        pareja_actual,
        repeticiones=REPETICIONES,
        limite_s=LIMITE_S
    )

    resultados.append(resultado)

    # Guardar los avances despues de cada pareja
    df = pd.concat(resultados, ignore_index=True)

    df.to_csv(
        CARPETA / "resultados_rutas.csv",
        index=False
    )

    print(
        f"Registros guardados: {len(df)}",
        flush=True
    )


# 3. GENERAR TABLA RESUMEN

print("\nRESUMEN POR RANGO")

resumen = E.resumen(df)

resumen.to_csv(
    CARPETA / "resumen_rutas.csv",
    index=False
)

print(resumen.round(6).to_string(index=False))

# 4. GENERAR RESUMEN GENERAL

general = (
    df.groupby("algoritmo")
    .agg(
        pruebas=("termino", "size"),
        terminaron=("termino", "sum"),
        rutas_optimas=("optimo", "sum"),
        tiempo_medio_s=("tiempo_s", "mean"),
        nodos_medios=("nodos_expandidos", "mean"),
        sobrecosto_medio_pct=("sobrecosto_pct", "mean")
    )
    .reset_index()
)

general["porcentaje_terminaron"] = (
    general["terminaron"] / general["pruebas"] * 100
)

general["porcentaje_optimo"] = (
    general["rutas_optimas"] / general["pruebas"] * 100
)

general["tiempo_medio_ms"] = (
    general["tiempo_medio_s"] * 1000
)

general.to_csv(
    CARPETA / "resumen_general.csv",
    index=False
)

print("\n--- RESUMEN GENERAL ---")

print(general.round(6).to_string(index=False))

# 5. GENERAR LAS TRES GRAFICAS ORIGINALES

print("\nGENERANDO GRAFICAS")

E.graficar(
    df,
    prefijo=str(CARPETA / "rutas")
)


# 6. GRAFICA ADICIONAL:
# NODOS EXPANDIDOS CONTRA DISTANCIA

fig, ax = plt.subplots(figsize=(10, 5.5))

for algoritmo in E.ORDEN_ALG:

    datos_alg = df[
        (df["algoritmo"] == algoritmo)
        & (df["termino"])
        & (df["costo_m"].notna())
        & (df["nodos_expandidos"] > 0)
    ]

    ax.scatter(
        datos_alg["dist_recta_m"],
        datos_alg["nodos_expandidos"],
        label=algoritmo,
        s=25,
        alpha=0.75
    )

ax.set_yscale("log")

ax.set_xlabel(
    "Distancia en linea recta entre origen y destino (m)"
)

ax.set_ylabel(
    "Nodos expandidos (escala log)"
)

ax.set_title(
    "Nodos expandidos contra distancia"
)

ax.legend(fontsize=8)

ax.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    CARPETA / "rutas_nodos_vs_distancia.png",
    dpi=200
)

plt.close()

# 7. GRAFICA ADICIONAL:
# SOBRECOSTO POR ALGORITMO

fig, ax = plt.subplots(figsize=(10, 5.5))

datos_sobrecosto = []

for algoritmo in E.ORDEN_ALG:

    valores = df.loc[
        (df["algoritmo"] == algoritmo)
        & (df["termino"])
        & (df["costo_m"].notna())
        & (df["costo_ucs_m"].notna()),
        "sobrecosto_pct"
    ].dropna()

    datos_sobrecosto.append(valores.to_numpy())

ax.boxplot(
    datos_sobrecosto,
    showmeans=True
)

ax.set_xticks(
    range(1, len(E.ORDEN_ALG) + 1)
)

ax.set_xticklabels(
    E.ORDEN_ALG,
    rotation=20,
    ha="right"
)

# Permite mostrar valores cero y sobrecostos grandes
ax.set_yscale("symlog", linthresh=1)

ax.set_xlabel("Algoritmo")

ax.set_ylabel(
    "Sobrecosto respecto a UCS (%)"
)

ax.set_title(
    "Distribucion del sobrecosto por algoritmo"
)

ax.axhline(
    y=0,
    linestyle="--",
    linewidth=1
)

ax.grid(axis="y", alpha=0.25)

plt.tight_layout()

plt.savefig(
    CARPETA / "rutas_sobrecosto_por_algoritmo.png",
    dpi=200
)

plt.close()

# 8. INFORMACION FINAL

tiempo_total = time.perf_counter() - inicio

print("\n--- EVALUACION AMPLIADA FINALIZADA ---")

print("Parejas evaluadas:", len(parejas))

print("Algoritmos evaluados:", df["algoritmo"].nunique())

print("Registros obtenidos:", len(df))

print(
    f"Tiempo total: {tiempo_total:.2f} segundos"
)

print(
    f"Tiempo total: {tiempo_total / 60:.2f} minutos"
)

print("Archivos guardados en:", CARPETA)
