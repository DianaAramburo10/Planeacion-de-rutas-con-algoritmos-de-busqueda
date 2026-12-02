"""
Evaluacion del componente 1 (Persona 2).

1. Tiempo de construccion del KD-Tree.
2. KD-Tree contra busqueda exhaustiva en 20 ubicaciones reales.
3. Validacion con 1000 puntos aleatorios y con SciPy.
4. Escalabilidad segun el numero de nodos.
"""

import math
import time
import random
from pathlib import Path
from statistics import mean

import osmnx as ox
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

from datos import cargar_grafo_conexo, latlon_a_xy
from kdtree import KDTree, construir_desde_grafo

SEMILLA = 42
NUM_ALEATORIOS = 1000
REPETICIONES = 10
CONSULTAS_ESCALABILIDAD = 100

CARPETA = Path(__file__).resolve().parent / "resultados_kdtree"
CARPETA.mkdir(exist_ok=True)

ox.settings.use_cache = True

# Limites del mapa descargado con OSMnx
LAT_MIN, LAT_MAX = 20.64381576645071, 20.82367983354929
LON_MIN, LON_MAX = -103.55024475587742, -103.3579252441226

LUGARES = [
    "Tec de Monterrey campus Guadalajara, Zapopan, Jalisco",
    "Plaza Andares, Zapopan, Jalisco",
    "Plaza Galerias Guadalajara, Zapopan, Jalisco",
    "Estadio Akron, Zapopan, Jalisco",
    "Bosque Los Colomos, Guadalajara, Jalisco",
    "Auditorio Telmex, Zapopan, Jalisco",
    "Biblioteca Publica Juan Jose Arreola, Zapopan, Jalisco",
    "CUCEA Universidad de Guadalajara, Zapopan, Jalisco",
    "CUCBA Universidad de Guadalajara, Zapopan, Jalisco",
    "Parque Metropolitano, Zapopan, Jalisco",
    "Basilica de Zapopan, Zapopan, Jalisco",
    "Plaza Patria, Zapopan, Jalisco",
    "Hospital Puerta de Hierro Andares, Zapopan, Jalisco",
    "Plaza Real Center, Zapopan, Jalisco",
    "Universidad Autonoma de Guadalajara, Zapopan, Jalisco",
    "Universidad Panamericana campus Guadalajara, Zapopan, Jalisco",
    "Club de Golf Las Lomas, Zapopan, Jalisco",
    "Parque de las Niñas y los Niños, Zapopan, Jalisco",
    "Estadio Panamericano de Beisbol, Zapopan, Jalisco",
    "Plaza San Isidro, Zapopan, Jalisco",
    # De respaldo, por si alguno no se encuentra o cae fuera del mapa
    "Mercado del Mar, Zapopan, Jalisco",
    "Parque Hundido, Zapopan, Jalisco",
    "Plaza Ciudadela, Zapopan, Jalisco",
    "Centro Cultural Constitución, Zapopan, Jalisco",
    "Museo de Arte de Zapopan, Zapopan, Jalisco",
    "Parque El Polvorin, Zapopan, Jalisco",
    "Glorieta Chapalita, Guadalajara, Jalisco",
    "Hospital Real San Jose Valle Real, Zapopan, Jalisco",
]


def dentro_del_mapa(lat, lon):
    return LAT_MIN <= lat <= LAT_MAX and LON_MIN <= lon <= LON_MAX


def obtener_ubicaciones():
    """
    Geocodifica LUGARES hasta juntar 20 dentro del mapa. Va guardando en
    ubicaciones_reales.csv para no volver a consultar los que ya salieron.
    """
    archivo = CARPETA / "ubicaciones_reales.csv"

    if archivo.exists():
        df = pd.read_csv(archivo)
        if len(df) == 20:
            return df
        registros = df.to_dict("records")
    else:
        registros = []

    nombres_guardados = {r["ubicacion"] for r in registros}

    for lugar in LUGARES:
        if len(registros) >= 20:
            break
        if lugar in nombres_guardados:
            continue
        try:
            print(f"Localizando: {lugar}")
            lat, lon = ox.geocode(lugar)

            if not dentro_del_mapa(lat, lon):
                print("  Fuera del area de estudio.")
                continue

            duplicado = any(
                math.isclose(lat, r["latitud"], rel_tol=0, abs_tol=1e-7)
                and math.isclose(lon, r["longitud"], rel_tol=0, abs_tol=1e-7)
                for r in registros)
            if duplicado:
                continue

            registros.append({"ubicacion": lugar, "latitud": lat, "longitud": lon})
            pd.DataFrame(registros).to_csv(archivo, index=False, encoding="utf-8-sig")
            print(f"  Coordenadas: {lat}, {lon}")

        except Exception as error:
            print(f"  No se pudo localizar: {error}")

    if len(registros) < 20:
        raise RuntimeError(f"Solo se obtuvieron {len(registros)} "
                           "ubicaciones validas. Se necesitan 20.")
    return pd.DataFrame(registros)


def medir_busqueda(funcion, x, y, repeticiones=1):
    """Corre funcion(x, y) varias veces; regresa id, distancia y tiempo promedio."""
    tiempos = []
    for _ in range(repeticiones):
        inicio = time.perf_counter()
        id_nodo, distancia = funcion(x, y)
        tiempos.append(time.perf_counter() - inicio)
    return id_nodo, distancia, mean(tiempos)


def distancias_coinciden(d1, d2):
    return math.isclose(d1, d2, rel_tol=1e-9, abs_tol=1e-6)


def evaluar_ubicaciones(arbol):
    print("\n--- EVALUACION DE 20 UBICACIONES ---")
    ubicaciones = obtener_ubicaciones()
    resultados = []

    for _, fila in ubicaciones.iterrows():
        lat, lon = fila["latitud"], fila["longitud"]
        x, y = latlon_a_xy(lat, lon)

        id_kd, dist_kd, tiempo_kd = medir_busqueda(arbol.vecino_mas_cercano, x, y, REPETICIONES)
        id_ex, dist_ex, tiempo_ex = medir_busqueda(arbol.busqueda_exhaustiva, x, y, REPETICIONES)

        coincide = id_kd == id_ex and distancias_coinciden(dist_kd, dist_ex)
        aceleracion = tiempo_ex / tiempo_kd

        resultados.append({
            "ubicacion": fila["ubicacion"],
            "latitud": lat,
            "longitud": lon,
            "x": x,
            "y": y,
            "id_kdtree": id_kd,
            "id_exhaustiva": id_ex,
            "distancia_kdtree_m": dist_kd,
            "distancia_exhaustiva_m": dist_ex,
            "tiempo_kdtree_s": tiempo_kd,
            "tiempo_exhaustiva_s": tiempo_ex,
            "aceleracion": aceleracion,
            "coincide": coincide,
        })
        print(f"{fila['ubicacion']} | Coincide: {coincide} | Aceleracion: {aceleracion:.2f}x")

    df = pd.DataFrame(resultados)
    df.to_csv(CARPETA / "evaluacion_20_ubicaciones.csv", index=False, encoding="utf-8-sig")
    return df


def generar_aleatorios():
    rng = random.Random(SEMILLA)
    consultas = []
    for _ in range(NUM_ALEATORIOS):
        lat = rng.uniform(LAT_MIN, LAT_MAX)
        lon = rng.uniform(LON_MIN, LON_MAX)
        x, y = latlon_a_xy(lat, lon)
        consultas.append((lat, lon, x, y))
    return consultas


def evaluar_aleatorios(arbol, consultas):
    print("\n--- VALIDACION CON PUNTOS ALEATORIOS ---")

    # SciPy solo sirve de referencia para comprobar el KD-Tree propio
    inicio = time.perf_counter()
    referencia = cKDTree(arbol.puntos)
    print(f"Tiempo de construccion SciPy: {time.perf_counter() - inicio:.9f} s")

    resultados = []
    for i, (lat, lon, x, y) in enumerate(consultas, start=1):
        id_kd, dist_kd, tiempo_kd = medir_busqueda(arbol.vecino_mas_cercano, x, y)
        id_ex, dist_ex, tiempo_ex = medir_busqueda(arbol.busqueda_exhaustiva, x, y)

        inicio = time.perf_counter()
        dist_sp, indice_sp = referencia.query((x, y))
        tiempo_sp = time.perf_counter() - inicio
        id_sp = arbol.ids[int(indice_sp)]

        coincide_ex = id_kd == id_ex and distancias_coinciden(dist_kd, dist_ex)
        # SciPy puede elegir otro id si hay empate, por eso se compara la distancia
        coincide_sp = distancias_coinciden(dist_kd, float(dist_sp))

        resultados.append({
            "consulta": i,
            "latitud": lat,
            "longitud": lon,
            "x": x,
            "y": y,
            "id_kdtree": id_kd,
            "id_exhaustiva": id_ex,
            "id_scipy": id_sp,
            "distancia_kdtree_m": dist_kd,
            "distancia_exhaustiva_m": dist_ex,
            "distancia_scipy_m": float(dist_sp),
            "tiempo_kdtree_s": tiempo_kd,
            "tiempo_exhaustiva_s": tiempo_ex,
            "tiempo_scipy_s": tiempo_sp,
            "aceleracion": tiempo_ex / tiempo_kd,
            "coincide_exhaustiva": coincide_ex,
            "coincide_scipy": coincide_sp,
        })
        if i % 100 == 0:
            print(f"Consultas evaluadas: {i}/{len(consultas)}")

    df = pd.DataFrame(resultados)
    df.to_csv(CARPETA / "evaluacion_1000_aleatorios.csv", index=False, encoding="utf-8-sig")
    return df


def evaluar_escalabilidad(arbol, consultas):
    print("\n--- EVALUACION DE ESCALABILIDAD ---")
    rng = random.Random(SEMILLA)
    total = len(arbol.puntos)
    tamanos = sorted({n for n in [100, 500, 1000, 2500, 5000, 10000, 20000, total]
                      if n <= total})

    # Un solo orden aleatorio: cada subconjunto chico queda dentro del grande
    indices = list(range(total))
    rng.shuffle(indices)
    consultas_prueba = consultas[:CONSULTAS_ESCALABILIDAD]

    resultados = []
    for n in tamanos:
        seleccion = indices[:n]
        puntos = [arbol.puntos[i] for i in seleccion]
        ids = [arbol.ids[i] for i in seleccion]

        tiempos_construccion = []
        for _ in range(REPETICIONES):
            subarbol = KDTree(puntos, ids)
            tiempos_construccion.append(subarbol.tiempo_construccion)

        tiempos_kd, tiempos_ex = [], []
        coincidencias = 0
        for _, _, x, y in consultas_prueba:
            id_kd, dist_kd, tiempo_kd = medir_busqueda(subarbol.vecino_mas_cercano, x, y)
            id_ex, dist_ex, tiempo_ex = medir_busqueda(subarbol.busqueda_exhaustiva, x, y)
            tiempos_kd.append(tiempo_kd)
            tiempos_ex.append(tiempo_ex)
            if id_kd == id_ex and distancias_coinciden(dist_kd, dist_ex):
                coincidencias += 1

        promedio_kd = mean(tiempos_kd)
        promedio_ex = mean(tiempos_ex)
        resultados.append({
            "nodos": n,
            "consultas": len(consultas_prueba),
            "tiempo_construccion_s": mean(tiempos_construccion),
            "tiempo_kdtree_s": promedio_kd,
            "tiempo_exhaustiva_s": promedio_ex,
            "aceleracion": promedio_ex / promedio_kd,
            "exactitud_pct": coincidencias / len(consultas_prueba) * 100,
        })
        print(f"Nodos: {n} | KD: {promedio_kd:.9f} s | Exhaustiva: {promedio_ex:.9f} s")

    df = pd.DataFrame(resultados)
    df.to_csv(CARPETA / "escalabilidad_kdtree.csv", index=False, encoding="utf-8-sig")
    return df


def _guardar(nombre):
    plt.tight_layout()
    plt.savefig(CARPETA / nombre, dpi=200)
    plt.close()


def generar_graficas(df_reales, df_aleatorios, df_escala):
    # 1. Tiempos en las 20 ubicaciones
    fig, ax = plt.subplots(figsize=(12, 6))
    indices = list(range(len(df_reales)))
    ax.bar([i - 0.2 for i in indices], df_reales["tiempo_kdtree_s"] * 1000,
           width=0.4, label="KD-Tree")
    ax.bar([i + 0.2 for i in indices], df_reales["tiempo_exhaustiva_s"] * 1000,
           width=0.4, label="Exhaustiva")
    ax.set_xticks(indices)
    ax.set_xticklabels([str(i + 1) for i in indices])
    ax.set_xlabel("Ubicacion real")
    ax.set_ylabel("Tiempo promedio (ms)")
    ax.set_title("Comparacion de tiempos en 20 ubicaciones")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    _guardar("tiempos_20_ubicaciones.png")

    # 2. Los tres metodos en las 1000 consultas
    metodos = ["KD-Tree propio", "Exhaustiva", "SciPy"]
    tiempos = [df_aleatorios[c].mean() * 1000
               for c in ["tiempo_kdtree_s", "tiempo_exhaustiva_s", "tiempo_scipy_s"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(metodos, tiempos)
    ax.set_ylabel("Tiempo promedio (ms)")
    ax.set_title("Comparacion en 1000 consultas aleatorias")
    ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.3)
    _guardar("comparacion_1000_consultas.png")

    # 3. Tiempo de busqueda contra numero de nodos
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(df_escala["nodos"], df_escala["tiempo_kdtree_s"] * 1000, marker="o", label="KD-Tree")
    ax.plot(df_escala["nodos"], df_escala["tiempo_exhaustiva_s"] * 1000, marker="s", label="Exhaustiva")
    ax.set_xlabel("Numero de nodos")
    ax.set_ylabel("Tiempo promedio (ms)")
    ax.set_title("Escalabilidad de las busquedas")
    ax.legend()
    ax.grid(alpha=0.3)
    _guardar("escalabilidad_busquedas.png")

    # 4. Tiempo de construccion
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(df_escala["nodos"], df_escala["tiempo_construccion_s"], marker="o")
    ax.set_xlabel("Numero de nodos")
    ax.set_ylabel("Tiempo de construccion (s)")
    ax.set_title("Tiempo de construccion del KD-Tree")
    ax.grid(alpha=0.3)
    _guardar("tiempo_construccion.png")


def mostrar_resumen(arbol, df_reales, df_aleatorios):
    tiempo_kd_real = df_reales["tiempo_kdtree_s"].mean()
    tiempo_ex_real = df_reales["tiempo_exhaustiva_s"].mean()
    tiempo_kd_aleatorio = df_aleatorios["tiempo_kdtree_s"].mean()
    tiempo_ex_aleatorio = df_aleatorios["tiempo_exhaustiva_s"].mean()

    resumen = {
        "nodos_grafo": len(arbol.puntos),
        "tiempo_construccion_s": arbol.tiempo_construccion,
        "ubicaciones_reales": len(df_reales),
        "exactitud_reales_pct": df_reales["coincide"].mean() * 100,
        "tiempo_kdtree_reales_s": tiempo_kd_real,
        "tiempo_exhaustiva_reales_s": tiempo_ex_real,
        "aceleracion_reales": tiempo_ex_real / tiempo_kd_real,
        "consultas_aleatorias": len(df_aleatorios),
        "exactitud_exhaustiva_pct": df_aleatorios["coincide_exhaustiva"].mean() * 100,
        "exactitud_scipy_pct": df_aleatorios["coincide_scipy"].mean() * 100,
        "tiempo_kdtree_aleatorios_s": tiempo_kd_aleatorio,
        "tiempo_exhaustiva_aleatorios_s": tiempo_ex_aleatorio,
        "tiempo_scipy_aleatorios_s": df_aleatorios["tiempo_scipy_s"].mean(),
        "aceleracion_aleatorios": tiempo_ex_aleatorio / tiempo_kd_aleatorio,
    }
    pd.DataFrame([resumen]).to_csv(CARPETA / "resumen_kdtree.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 55)
    print("RESUMEN FINAL DE LA EVALUACION")
    print("=" * 55)
    print(f"Nodos del grafo: {len(arbol.puntos)}")
    print(f"Tiempo de construccion: {arbol.tiempo_construccion:.6f} s")

    print("\n20 UBICACIONES REALES")
    print(f"Exactitud: {resumen['exactitud_reales_pct']:.2f}%")
    print(f"Tiempo KD-Tree: {tiempo_kd_real:.9f} s")
    print(f"Tiempo exhaustiva: {tiempo_ex_real:.9f} s")
    print(f"Aceleracion: {resumen['aceleracion_reales']:.2f}x")

    print("\n1000 CONSULTAS ALEATORIAS")
    print(f"Coincidencia con exhaustiva: {resumen['exactitud_exhaustiva_pct']:.2f}%")
    print(f"Coincidencia con SciPy: {resumen['exactitud_scipy_pct']:.2f}%")
    print(f"Tiempo KD-Tree: {tiempo_kd_aleatorio:.9f} s")
    print(f"Tiempo exhaustiva: {tiempo_ex_aleatorio:.9f} s")
    print(f"Tiempo SciPy: {resumen['tiempo_scipy_aleatorios_s']:.9f} s")
    print(f"Aceleracion: {resumen['aceleracion_aleatorios']:.2f}x")

    print(f"\nResultados guardados en:\n{CARPETA}")


def main():
    print("--- CARGANDO GRAFO ---")
    G = cargar_grafo_conexo()

    print("\n--- CONSTRUYENDO KD-TREE ---")
    arbol = construir_desde_grafo(G)
    print(f"Nodos: {len(arbol.puntos)}")
    print(f"Tiempo de construccion: {arbol.tiempo_construccion:.9f} s")

    df_reales = evaluar_ubicaciones(arbol)
    consultas = generar_aleatorios()
    df_aleatorios = evaluar_aleatorios(arbol, consultas)
    df_escala = evaluar_escalabilidad(arbol, consultas)

    generar_graficas(df_reales, df_aleatorios, df_escala)
    mostrar_resumen(arbol, df_reales, df_aleatorios)


if __name__ == "__main__":
    main()
