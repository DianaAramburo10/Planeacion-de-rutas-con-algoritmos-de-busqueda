"""
Datos del mapa (Persona 2).

Carga el grafo de calles alrededor del Tec GDL, lo proyecta a UTM 13N
y da las funciones que usan el KD-Tree, el planeador y emergencias.
"""

import math
from pathlib import Path

import osmnx as ox
from pyproj import Transformer

ox.settings.use_cache = True
ox.settings.log_console = True

DIRECCION = "Tec de Monterrey campus Guadalajara, Zapopan, Jalisco, 45201, México"
DISTANCIA = 10000
TIPO_RED = "drive"
CRS = "EPSG:32613"          # UTM zona 13N, en metros
ARCHIVO_GRAFO = Path(__file__).resolve().parent / "grafo_tec.graphml"

_G = None
_G_CONEXO = None

# always_xy=True para que el orden sea (lon, lat) y no (lat, lon)
_a_xy = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
_a_latlon = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)


def cargar_grafo():
    """Lee el grafo del .graphml; si no existe lo descarga y lo guarda."""
    global _G
    if _G is not None:
        return _G

    if ARCHIVO_GRAFO.exists():
        print("Cargando grafo desde archivo local...")
        G = ox.load_graphml(filepath=ARCHIVO_GRAFO)
        G = ox.project_graph(G, to_crs=CRS)
    else:
        print("Descargando mapa de OpenStreetMap...")
        G = ox.graph_from_address(DIRECCION, dist=DISTANCIA, network_type=TIPO_RED)
        G = ox.project_graph(G, to_crs=CRS)
        ox.save_graphml(G, filepath=ARCHIVO_GRAFO)

    _G = G
    print("Grafo cargado correctamente.")
    print(f"Numero de nodos: {G.number_of_nodes()}")
    print(f"Numero de aristas: {G.number_of_edges()}")
    return _G


def cargar_grafo_conexo():
    """Componente fuertemente conexa mas grande (hay ruta entre cualquier par)."""
    global _G_CONEXO
    if _G_CONEXO is None:
        _G_CONEXO = ox.truncate.largest_component(cargar_grafo(), strongly=True)
    return _G_CONEXO


def latlon_a_xy(lat, lon):
    x, y = _a_xy.transform(lon, lat)
    return x, y


def xy_a_latlon(x, y):
    lon, lat = _a_latlon.transform(x, y)
    return lat, lon


def costo(u, v):
    """Longitud de u -> v. Si hay aristas paralelas se toma la mas corta."""
    G = cargar_grafo()
    return min(arista["length"] for arista in G[u][v].values())


def distancia_recta(u, v):
    G = cargar_grafo()
    return math.dist((G.nodes[u]["x"], G.nodes[u]["y"]),
                     (G.nodes[v]["x"], G.nodes[v]["y"]))


if __name__ == "__main__":
    G = cargar_grafo()
    print(f"\nTipo: {type(G).__name__}  CRS: {G.graph['crs']}  Dirigido: {G.is_directed()}")

    u, v = next(iter(G.edges()))
    print(f"\nArista de prueba {u} -> {v}")
    print(f"Costo: {costo(u, v):.2f} m   Distancia recta: {distancia_recta(u, v):.2f} m")

    # Ida y vuelta UTM -> lat/lon -> UTM; el error debe ser ~0
    x, y = G.nodes[u]["x"], G.nodes[u]["y"]
    lat, lon = xy_a_latlon(x, y)
    x2, y2 = latlon_a_xy(lat, lon)
    print(f"\n({x}, {y}) -> ({lat}, {lon}) -> ({x2}, {y2})")
    print(f"Error de conversion: {math.dist((x, y), (x2, y2)):.8f} m")

    ox.plot_graph(G, node_size=1, edge_linewidth=0.5)
