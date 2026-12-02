"""
Evaluacion del servicio de emergencias (Persona 3).

Pregunta: el hospital que asigna Voronoi (el mas cercano en linea recta)
es tambien el mas cercano por calles?

Para cada ubicacion al azar se compara el hospital de Voronoi contra la
distancia por calles a TODOS los hospitales (un UCS propio que no para
en el primero) y se calcula la ruta con el algoritmo por defecto.

    python evaluacion_emergencias.py          (500 ubicaciones)
    python evaluacion_emergencias.py 1000

Los resultados quedan en resultados_emergencias/.
"""

import heapq
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from shapely.geometry import Point
from shapely.prepared import prep

import datos
import emergencias as em
from busquedas import DEFECTO, planear_ruta


CARPETA = Path(__file__).resolve().parent / "resultados_emergencias"
SEMILLA = 42
N_UBICACIONES = 500
LIMITE_S = 60
INF = float("inf")


# ---------- Ubicaciones de prueba ----------

def generar_ubicaciones(n=N_UBICACIONES, semilla=SEMILLA):
    """Puntos uniformes dentro del area: se generan en el rectangulo y se tiran los de afuera."""
    rng = np.random.default_rng(semilla)
    area = em.contorno()
    area_prep = prep(area)
    minx, miny, maxx, maxy = area.bounds

    puntos = []
    while len(puntos) < n:
        x = rng.uniform(minx, maxx)
        y = rng.uniform(miny, maxy)
        if area_prep.contains(Point(x, y)):
            lat, lon = datos.xy_a_latlon(x, y)
            puntos.append({"id": len(puntos), "x": x, "y": y,
                           "lat": lat, "lon": lon})
    return pd.DataFrame(puntos)


# ---------- UCS hacia todos los hospitales ----------

def ucs_a_hospitales(G, v_start, objetivos):
    """
    UCS como en la presentacion: cola de prioridad por costo, se marca
    explorado al SACAR de la frontera, los duplicados se ignoran y parents
    guarda (padre, costo). La diferencia es que no para en un destino:
    sigue hasta explorar todos los 'objetivos'. Regresa la distancia a
    cada objetivo y parents para reconstruir rutas.
    """
    frontier = [(0.0, v_start)]
    parents = {v_start: (None, 0.0)}
    explored = set()
    faltan = set(objetivos)
    distancias = {}

    while frontier and faltan:
        costo, v = heapq.heappop(frontier)
        if v in explored:
            continue
        explored.add(v)

        if v in faltan:
            distancias[v] = costo
            faltan.discard(v)

        for w in G.successors(v):
            if w in explored:
                continue
            nuevo = costo + datos.costo(v, w)
            if w not in parents or nuevo < parents[w][1]:
                parents[w] = (v, nuevo)
                heapq.heappush(frontier, (nuevo, w))

    for v in faltan:     # no alcanzables; no pasa en el grafo fuertemente conexo
        distancias[v] = INF
    return distancias, parents


def camino_desde_parents(parents, destino):
    camino = []
    v = destino
    while v is not None:
        camino.append(v)
        v = parents[v][0]
    return camino[::-1]


# ---------- Evaluacion ----------

def evaluar(ubicaciones, limite_s=LIMITE_S):
    G = em._grafo()
    arbol = em._arbol()
    hospitales = em.cargar_hospitales()
    nodos_hospital = set(int(n) for n in hospitales["nodo"])

    filas = []
    inicio = time.perf_counter()
    for k, u in enumerate(ubicaciones.itertuples()):

        # Voronoi
        t0 = time.perf_counter()
        i_vor, h_vor, dentro = em.hospital_de_region(u.x, u.y)
        t_voronoi = time.perf_counter() - t0

        # Nodo del usuario
        nodo_u, dist_calle = arbol.vecino_mas_cercano(u.x, u.y)

        # Distancia por calles a todos los hospitales
        t0 = time.perf_counter()
        dist_nodo, _ = ucs_a_hospitales(G, nodo_u, nodos_hospital)
        t_ucs = time.perf_counter() - t0

        dist_vial = np.array([dist_nodo[int(n)] for n in hospitales["nodo"]])
        orden = np.argsort(dist_vial, kind="stable")
        i_vial = int(orden[0])

        d_vor = dist_vial[i_vor]
        d_min = dist_vial[i_vial]
        # Se compara la distancia y no el indice: dos hospitales pueden compartir nodo
        coincide = bool(np.isclose(d_vor, d_min))
        lugar = int(np.sum(dist_vial < d_vor - 1e-6)) + 1

        # Ruta real que usaria la app (algoritmo por defecto)
        r = planear_ruta(nodo_u, int(h_vor["nodo"]), limite_s=limite_s)

        filas.append({
            "id": u.id, "lat": u.lat, "lon": u.lon, "x": u.x, "y": u.y,
            "dist_a_calle_m": dist_calle,
            "hospital_voronoi": h_vor["nombre"],
            "hospital_vial": hospitales.iloc[i_vial]["nombre"],
            "indice_voronoi": i_vor, "indice_vial": i_vial,
            "recta_voronoi_m": float(np.hypot(h_vor["x"] - u.x,
                                              h_vor["y"] - u.y)),
            "vial_voronoi_m": d_vor,
            "vial_minima_m": d_min,
            "metros_extra": d_vor - d_min,
            "pct_extra": 100 * (d_vor - d_min) / d_min if d_min > 0 else 0.0,
            "coincide": coincide,
            "lugar_voronoi": lugar,
            "t_voronoi_ms": t_voronoi * 1000,
            "t_ucs_todos_ms": t_ucs * 1000,
            "ruta_termino": r["termino"],
            "ruta_costo_m": r["costo_m"],
            "ruta_tiempo_ms": r["tiempo_s"] * 1000,
            "ruta_nodos": r["nodos_expandidos"],
            "ruta_optima": (r["termino"] and r["costo_m"] is not None
                            and bool(np.isclose(r["costo_m"], d_vor))),
        })

        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(ubicaciones)} ubicaciones "
                  f"({time.perf_counter() - inicio:.0f} s)")

    return pd.DataFrame(filas)


def resumen(df):
    no = df[~df["coincide"]]
    termino = df[df["ruta_termino"]]
    filas = [
        ("Ubicaciones evaluadas", len(df)),
        ("Hospitales y clínicas", len(em.cargar_hospitales())),
        ("Coincidencia Voronoi = más cercano por calles (%)",
         100 * df["coincide"].mean()),
        ("Ubicaciones donde no coincide", len(no)),
        ("Metros extra promedio cuando no coincide",
         no["metros_extra"].mean() if len(no) else 0),
        ("Metros extra mediana cuando no coincide",
         no["metros_extra"].median() if len(no) else 0),
        ("Metros extra máximo", df["metros_extra"].max()),
        ("% extra promedio cuando no coincide",
         no["pct_extra"].mean() if len(no) else 0),
        ("Hospital de Voronoi en 2º lugar por calles (%)",
         100 * (df["lugar_voronoi"] == 2).mean()),
        ("Hospital de Voronoi en 3er lugar o peor (%)",
         100 * (df["lugar_voronoi"] >= 3).mean()),
        ("Distancia por calles promedio al hospital de Voronoi (m)",
         df["vial_voronoi_m"].mean()),
        (f"Rutas con {DEFECTO} que terminaron (%)",
         100 * df["ruta_termino"].mean()),
        (f"Rutas con {DEFECTO} de costo óptimo (%)",
         100 * df["ruta_optima"].mean()),
        ("Tiempo promedio de consulta Voronoi (ms)",
         df["t_voronoi_ms"].mean()),
        ("Tiempo promedio de UCS a todos los hospitales (ms)",
         df["t_ucs_todos_ms"].mean()),
        (f"Tiempo promedio de la ruta con {DEFECTO} (ms)",
         termino["ruta_tiempo_ms"].mean()),
    ]
    return pd.DataFrame(filas, columns=["Métrica", "Valor"])


def coincidencia_por_distancia(df):
    """Coincidencia segun que tan lejos (en linea recta) queda el hospital."""
    rangos = [0, 1000, 2000, 3000, 5000, np.inf]
    etiquetas = ["< 1 km", "1–2 km", "2–3 km", "3–5 km", "> 5 km"]
    grupo = pd.cut(df["recta_voronoi_m"], rangos, labels=etiquetas)
    tabla = (df.groupby(grupo, observed=False)
               .agg(ubicaciones=("coincide", "size"),
                    coincidencia_pct=("coincide", "mean"),
                    metros_extra_prom=("metros_extra", "mean")))
    tabla["coincidencia_pct"] *= 100
    tabla.index.name = "Distancia en línea recta al hospital de Voronoi"
    return tabla.reset_index()


# ---------- Graficas ----------

def _dibujar_regiones(ax):
    hospitales = em.cargar_hospitales()
    for region in em.construir_voronoi():
        for parte in getattr(region, "geoms", [region]):
            xs, ys = parte.exterior.xy
            ax.fill(xs, ys, facecolor="#EEF2F6", edgecolor="#9AA7B4",
                    linewidth=0.6)
    for h in hospitales.itertuples():
        ax.scatter(h.x, h.y, s=22, zorder=3, edgecolors="white",
                   linewidths=0.6,
                   c="#B42318" if h.tipo == "hospital" else "#D9822B")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def graficar(df):
    CARPETA.mkdir(exist_ok=True)

    # 0. Regiones de Voronoi solas
    fig, ax = plt.subplots(figsize=(8, 8))
    _dibujar_regiones(ax)
    ax.set_title("Regiones de Voronoi de hospitales (rojo) y clínicas (naranja)")
    fig.tight_layout()
    fig.savefig(CARPETA / "regiones_voronoi.png", dpi=200)
    plt.close(fig)

    # 1. Mapa: ubicaciones que coinciden y que no
    fig, ax = plt.subplots(figsize=(8, 8))
    _dibujar_regiones(ax)
    si, no = df[df["coincide"]], df[~df["coincide"]]
    ax.scatter(si["x"], si["y"], s=10, c="#2E7D4F", alpha=0.8,
               label=f"Coincide ({len(si)})", zorder=2)
    ax.scatter(no["x"], no["y"], s=14, c="#1F2933", marker="x",
               label=f"No coincide ({len(no)})", zorder=4)
    ax.set_title("Hospital de Voronoi contra hospital más cercano por calles")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(CARPETA / "mapa_coincidencia.png", dpi=200)
    plt.close(fig)

    # 2. Histograma de metros extra cuando no coincide
    if len(no):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(no["metros_extra"], bins=20, color="#1F5FAD",
                edgecolor="white")
        ax.axvline(no["metros_extra"].mean(), color="#B42318",
                   linestyle="--",
                   label=f"Promedio: {no['metros_extra'].mean():.0f} m")
        ax.set_xlabel("Metros extra al ir al hospital de Voronoi")
        ax.set_ylabel("Ubicaciones")
        ax.set_title("Distancia adicional cuando Voronoi no coincide")
        ax.legend()
        fig.tight_layout()
        fig.savefig(CARPETA / "histograma_metros_extra.png", dpi=200)
        plt.close(fig)

    # 3. Coincidencia por distancia
    tabla = coincidencia_por_distancia(df)
    fig, ax = plt.subplots(figsize=(7, 4))
    barras = ax.bar(tabla.iloc[:, 0].astype(str), tabla["coincidencia_pct"],
                    color="#1F5FAD")
    for b, n in zip(barras, tabla["ubicaciones"]):
        ax.annotate(f"n={n}", (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Coincidencia (%)")
    ax.set_xlabel("Distancia en línea recta al hospital de Voronoi")
    ax.set_title("Coincidencia según la distancia al hospital")
    fig.tight_layout()
    fig.savefig(CARPETA / "coincidencia_por_distancia.png", dpi=200)
    plt.close(fig)

    # 4. Tiempos: Voronoi contra UCS a todos los hospitales
    fig, ax = plt.subplots(figsize=(6, 4))
    valores = [df["t_voronoi_ms"].mean(), df["t_ucs_todos_ms"].mean()]
    ax.bar(["Consulta Voronoi", "UCS a todos los\nhospitales"], valores,
           color=["#1F5FAD", "#9AA7B4"])
    ax.set_yscale("log")
    ax.set_ylabel("Tiempo promedio (ms, escala log)")
    ax.set_title("Costo de decidir el hospital")
    for i, v in enumerate(valores):
        ax.annotate(f"{v:.2f} ms", (i, v), ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(CARPETA / "tiempos_decision.png", dpi=200)
    plt.close(fig)

    # 5. Ejemplos con las dos rutas: el peor caso y un caso tipico
    #    (el mas cercano a la mediana de metros extra)
    if len(no):
        ordenados = no.sort_values("metros_extra")
        graficar_caso(ordenados.iloc[-1], "ejemplo_peor_caso.png")
        mediana = no["metros_extra"].median()
        tipico = no.iloc[(no["metros_extra"] - mediana).abs().argsort().iloc[0]]
        graficar_caso(tipico, "ejemplo_caso_tipico.png")


def graficar_caso(caso, archivo):
    """Mapa con la ruta al hospital de Voronoi (rojo) y al mas cercano por calles (verde)."""
    G = em._grafo()
    hospitales = em.cargar_hospitales()
    nodo_u, _ = em._arbol().vecino_mas_cercano(caso["x"], caso["y"])
    h_vor = hospitales.iloc[int(caso["indice_voronoi"])]
    h_vial = hospitales.iloc[int(caso["indice_vial"])]
    _, parents = ucs_a_hospitales(G, nodo_u, {int(h_vor["nodo"]),
                                              int(h_vial["nodo"])})

    fig, ax = plt.subplots(figsize=(8, 8))
    _dibujar_regiones(ax)
    rutas = [(h_vor, "#B42318", 5, "Ruta al hospital de Voronoi"),
             (h_vial, "#2E7D4F", 2.5, "Ruta al más cercano por calles")]
    todos_x, todos_y = [caso["x"]], [caso["y"]]
    for h, color, grosor, etiqueta in rutas:
        camino = camino_desde_parents(parents, int(h["nodo"]))
        coords = em.coordenadas_ruta(camino)          # forma real de las calles
        xy = [datos.latlon_a_xy(lat, lon) for lat, lon in coords]
        xs, ys = [p[0] for p in xy], [p[1] for p in xy]
        ax.plot(xs, ys, color=color, linewidth=grosor, label=etiqueta, zorder=4)
        ax.scatter(h["x"], h["y"], s=140, marker="P", c=color,
                   edgecolors="white", linewidths=1.2, zorder=6)
        todos_x += xs + [h["x"]]
        todos_y += ys + [h["y"]]
    ax.scatter(caso["x"], caso["y"], s=80, c="#1F2933", zorder=5,
               label="Ubicación")

    # Encuadre que incluye las dos rutas completas
    margen = 600
    ax.set_xlim(min(todos_x) - margen, max(todos_x) + margen)
    ax.set_ylim(min(todos_y) - margen, max(todos_y) + margen)
    ax.set_title(f"Voronoi: {h_vor['nombre']} ({caso['vial_voronoi_m']:.0f} m)\n"
                 f"Por calles: {h_vial['nombre']} ({caso['vial_minima_m']:.0f} m)",
                 fontsize=10)
    ax.legend(loc="best", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(CARPETA / archivo, dpi=200)
    plt.close(fig)



if __name__ == "__main__":
    plt.switch_backend("Agg")       # solo guardar imagenes, sin ventanas
    n = int(sys.argv[1]) if len(sys.argv) > 1 else N_UBICACIONES
    CARPETA.mkdir(exist_ok=True)

    print(f"Generando {n} ubicaciones (semilla {SEMILLA})...")
    ubicaciones = generar_ubicaciones(n)
    ubicaciones.to_csv(CARPETA / "ubicaciones.csv", index=False)

    print("Evaluando...")
    df = evaluar(ubicaciones)
    df.to_csv(CARPETA / "evaluacion_emergencias.csv", index=False)

    tabla = resumen(df)
    tabla.to_csv(CARPETA / "resumen_emergencias.csv", index=False)
    por_dist = coincidencia_por_distancia(df)
    por_dist.to_csv(CARPETA / "coincidencia_por_distancia.csv", index=False)

    graficar(df)

    pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
    print("\n" + tabla.to_string(index=False))
    print("\n" + por_dist.to_string(index=False))
    print(f"\nResultados guardados en {CARPETA}")
