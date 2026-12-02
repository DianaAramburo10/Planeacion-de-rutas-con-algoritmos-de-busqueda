
"""
datos.py
Persona 2 - Base de datos geografica.

Descarga, almacena y proyecta el grafo de OpenStreetMap.
Proporciona las funciones necesarias para el KD-Tree,
el planeador de rutas y el sistema de emergencias.
"""

import math
from pathlib import Path

import osmnx as ox
from pyproj import Transformer

ox.settings.use_cache = True
ox.settings.log_console = True


# Configuracion del mapa

DIRECCION = (
    "Tec de Monterrey campus Guadalajara, "
    "Zapopan, Jalisco, 45201, México"
)

DISTANCIA = 10000
TIPO_RED = "drive"
CRS = "EPSG:32613"

ARCHIVO_GRAFO = Path(__file__).resolve().parent / "grafo_tec.graphml"


# Variables globales

_G = None
_G_CONEXO = None


# Transformadores de coordenadas

_a_xy = Transformer.from_crs(
    "EPSG:4326",
    CRS,
    always_xy=True
)

_a_latlon = Transformer.from_crs(
    CRS,
    "EPSG:4326",
    always_xy=True
)


# --------------------------------------------------
# 1. Cargar el grafo
# --------------------------------------------------

def cargar_grafo():
    """
    Carga el grafo desde un archivo local.
    Si no existe, lo descarga y lo guarda.
    """

    global _G

    if _G is not None:
        return _G

    if ARCHIVO_GRAFO.exists():

        print("Cargando grafo desde archivo local...")

        G = ox.load_graphml(
            filepath=ARCHIVO_GRAFO
        )

        # Asegurar que el grafo tenga la proyeccion acordada
        G = ox.project_graph(G, to_crs=CRS)

    else:

        print("Descargando mapa de OpenStreetMap...")

        G = ox.graph_from_address(
            DIRECCION,
            dist=DISTANCIA,
            network_type=TIPO_RED
        )

        print("Proyectando grafo a UTM 13N...")

        G = ox.project_graph(
            G,
            to_crs=CRS
        )

        print("Guardando grafo...")

        ox.save_graphml(
            G,
            filepath=ARCHIVO_GRAFO
        )

    _G = G

    
    print("Grafo cargado correctamente.")
    print(f"Numero de nodos: {G.number_of_nodes()}")
    print(f"Numero de aristas: {G.number_of_edges()}")

    return _G

def cargar_grafo_conexo():
    """Componente fuertemente conexa mas grande."""
    global _G_CONEXO

    if _G_CONEXO is None:
        _G_CONEXO = ox.truncate.largest_component(
            cargar_grafo(),
            strongly=True
        )

    return _G_CONEXO
# --------------------------------------------------
# 2. Convertir latitud y longitud a coordenadas XY
# --------------------------------------------------

def latlon_a_xy(lat, lon):
    """
    Convierte coordenadas geograficas a coordenadas
    planas UTM expresadas en metros.

    Entrada: latitud, longitud.
    Salida: x, y.
    """

    x, y = _a_xy.transform(lon, lat)

    return x, y


# --------------------------------------------------
# 3. Convertir coordenadas XY a latitud y longitud
# --------------------------------------------------

def xy_a_latlon(x, y):
    """
    Convierte coordenadas planas UTM a coordenadas
    geograficas.

    Entrada: x, y.
    Salida: latitud, longitud.
    """

    lon, lat = _a_latlon.transform(x, y)

    return lat, lon


# --------------------------------------------------
# 4. Costo entre dos nodos
# --------------------------------------------------

def costo(u, v):
    """
    Regresa la longitud minima entre las aristas
    paralelas que conectan el nodo u con el nodo v.
    """

    G = cargar_grafo()

    return min(
        datos_arista["length"]
        for datos_arista in G[u][v].values()
    )


# --------------------------------------------------
# 5. Distancia en linea recta
# --------------------------------------------------

def distancia_recta(u, v):
    """
    Calcula la distancia euclidiana entre dos nodos
    utilizando sus coordenadas proyectadas.
    """

    G = cargar_grafo()

    punto_u = (
        G.nodes[u]["x"],
        G.nodes[u]["y"]
    )

    punto_v = (
        G.nodes[v]["x"],
        G.nodes[v]["y"]
    )

    return math.dist(punto_u, punto_v)


# --------------------------------------------------
# Prueba del modulo
# --------------------------------------------------

if __name__ == "__main__":

    G = cargar_grafo()

    print("\n--- INFORMACION DEL GRAFO ---")

    print(f"Tipo: {type(G).__name__}")
    print(f"CRS: {G.graph['crs']}")
    print(f"Nodos: {G.number_of_nodes()}")
    print(f"Aristas: {G.number_of_edges()}")
    print(f"Dirigido: {G.is_directed()}")

    # Seleccionar una arista para realizar pruebas

    u, v = next(iter(G.edges()))

    print("\n--- PRUEBA DE NODOS ---")

    print(f"Nodo origen: {u}")
    print(f"Nodo destino: {v}")

    print(f"Costo: {costo(u, v):.2f} metros")

    print(
        f"Distancia recta: "
        f"{distancia_recta(u, v):.2f} metros"
    )

    # Prueba de conversion de coordenadas

    x = G.nodes[u]["x"]
    y = G.nodes[u]["y"]

    lat, lon = xy_a_latlon(x, y)

    x2, y2 = latlon_a_xy(lat, lon)

    print("\n--- PRUEBA DE COORDENADAS ---")

    print(f"Coordenadas originales: ({x}, {y})")
    print(f"Latitud: {lat}")
    print(f"Longitud: {lon}")
    print(f"Coordenadas recuperadas: ({x2}, {y2})")

    error = math.dist((x, y), (x2, y2))

    print(f"Error de conversion: {error:.8f} metros")

    # Visualizar el mapa

    print("\nMostrando mapa...")

    ox.plot_graph(
        G,
        node_size=1,
        edge_linewidth=0.5
    )
