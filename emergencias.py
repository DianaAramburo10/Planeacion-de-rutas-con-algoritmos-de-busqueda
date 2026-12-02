"""
Servicio de emergencias (Persona 3).

Dada una ubicacion, busca el hospital que le toca segun el diagrama de
Voronoi de los hospitales y calcula la ruta hacia el.

Usa datos.py y kdtree.py (Persona 2) y planear_ruta() de busquedas.py (Persona 1).
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import osmnx as ox
from scipy.spatial import Voronoi
from shapely.geometry import MultiPoint, Point, Polygon
from shapely.prepared import prep

import datos
from kdtree import construir_desde_grafo
from busquedas import planear_ruta


CENTRO = (20.7347699, -103.4550791)          # Tec GDL, mismo centro que el grafo

# Un lugar entra si tiene cualquiera de las dos etiquetas; en OSM
# algunos hospitales solo traen amenity y otros solo healthcare.
ETIQUETAS = {"amenity": ["hospital", "clinic"],
             "healthcare": ["hospital", "clinic"]}

# Hospitales que no estan en OpenStreetMap. Coordenadas de Google Maps
# (clic derecho sobre el lugar). tipo: "hospital" o "clinic".
HOSPITALES_MANUALES = [
    {"nombre": "50 Doctors Zapopan", "tipo": "hospital",
     "lat": 20.731199, "lon": -103.4522745},
    {"nombre": "Hospital Ángeles Andares", "tipo": "hospital",
     "lat": 20.704201, "lon": -103.415126},
]

ARCHIVO_HOSPITALES = Path(__file__).resolve().parent / "hospitales.csv"

# Dos lugares a menos de esto cuentan como el mismo. En OSM a veces sale
# el edificio y el punto, o el mismo hospital con dos nombres
# (p. ej. "Hospital Regional ISSSTE" y "Dr. Valentin Gomez Farias").
DISTANCIA_DUPLICADO_M = 100

# OSM los marca como hospital/clinic pero no atienden emergencias.
NO_EMERGENCIAS = [
    "Aloe Home Spa",
    "Centro Integral del Masaje",
    "Orbapie podólogo",
    "Sigue Fisioterapia Efectiva Centro Acuático",
    "Alphabiotico",
    "Esclerosis Múltiple Jalisco A.C.",
    "Centro de Cirugía Plástica Estética y Reconstructiva de Occidente",
]

# Se calculan una sola vez
_G = None
_ARBOL = None
_HOSPITALES = None
_REGIONES = None
_REGIONES_PREP = None   # las mismas regiones "preparadas" para consultas rapidas
_CONTORNO = None


def _grafo():
    global _G
    if _G is None:
        _G = datos.cargar_grafo_conexo()
    return _G


def _arbol():
    global _ARBOL
    if _ARBOL is None:
        _ARBOL = construir_desde_grafo(_grafo())
    return _ARBOL


def contorno():
    """Area de estudio: casco convexo de los nodos del grafo."""
    global _CONTORNO
    if _CONTORNO is None:
        puntos = [(d["x"], d["y"]) for _, d in _grafo().nodes(data=True)]
        _CONTORNO = MultiPoint(puntos).convex_hull
    return _CONTORNO


# ---------- Hospitales ----------

def _tipo(fila):
    for campo in ["amenity", "healthcare"]:
        valor = fila.get(campo)
        if valor in ("hospital", "clinic"):
            return valor
    return "clinic"


def _nombre(fila):
    # Muchos lugares no tienen 'name' pero si alguno de estos otros campos
    for campo in ["name", "official_name", "alt_name", "operator", "brand"]:
        valor = fila.get(campo)
        if isinstance(valor, str) and valor.strip():
            return valor.strip()
    tipo = "Clínica" if _tipo(fila) == "clinic" else "Hospital"
    return f"{tipo} sin nombre"


def _descargar_hospitales():
    """Baja hospitales y clinicas de OSM (necesita internet) y agrega los manuales."""
    gdf = ox.features_from_point(CENTRO, tags=ETIQUETAS, dist=datos.DISTANCIA)
    gdf = gdf.to_crs(datos.CRS)
    centroides = gdf.geometry.centroid      # los edificios se vuelven un punto

    filas = []
    for (_, fila), punto in zip(gdf.iterrows(), centroides):
        filas.append({"nombre": _nombre(fila), "tipo": _tipo(fila),
                      "x": punto.x, "y": punto.y, "fuente": "osm"})

    for manual in HOSPITALES_MANUALES:
        x, y = datos.latlon_a_xy(manual["lat"], manual["lon"])
        filas.append({"nombre": manual["nombre"], "tipo": manual["tipo"],
                      "x": x, "y": y, "fuente": "manual"})

    return pd.DataFrame(filas)


def _quitar_duplicados(df):
    """
    Voronoi falla con dos puntos iguales, y no tiene caso tener dos regiones
    para el mismo lugar. De cada grupo a menos de DISTANCIA_DUPLICADO_M se
    queda uno: primero el manual, luego hospital antes que clinica, luego
    el que tiene nombre y al final el nombre mas largo.
    """
    df = df.copy()
    df["_prioridad"] = [
        (fuente == "manual", tipo == "hospital", "sin nombre" not in nombre, len(nombre))
        for fuente, tipo, nombre in zip(df["fuente"], df["tipo"], df["nombre"])
    ]
    df = df.sort_values("_prioridad", ascending=False)

    conservar = []
    for _, fila in df.iterrows():
        repetido = any(np.hypot(fila["x"] - otra["x"], fila["y"] - otra["y"])
                       < DISTANCIA_DUPLICADO_M for otra in conservar)
        if not repetido:
            conservar.append(fila)

    return (pd.DataFrame(conservar).drop(columns="_prioridad")
            .sort_values(["tipo", "nombre"]).reset_index(drop=True))


def _calle_de_nodo(nodo):
    for _, _, arista in _grafo().edges(nodo, data=True):
        calle = arista.get("name")
        if isinstance(calle, list):
            calle = calle[0]
        if isinstance(calle, str) and calle.strip():
            return calle.strip()
    return None


def cargar_hospitales(forzar_descarga=False):
    """
    DataFrame con nombre, tipo, x, y, fuente, lat, lon, nodo, distancia_nodo_m.
    La primera vez descarga y guarda hospitales.csv; despues solo lo lee,
    asi todo el equipo usa los mismos hospitales.
    """
    global _HOSPITALES
    if _HOSPITALES is not None and not forzar_descarga:
        return _HOSPITALES

    if ARCHIVO_HOSPITALES.exists() and not forzar_descarga:
        df = pd.read_csv(ARCHIVO_HOSPITALES)
    else:
        df = _descargar_hospitales()
        df = df[~df["nombre"].isin(NO_EMERGENCIAS)]
        df = _quitar_duplicados(df)

        area = prep(contorno())
        df = df[[area.contains(Point(x, y)) for x, y in zip(df["x"], df["y"])]]
        df = df.reset_index(drop=True)

        # Nodo de calle mas cercano a cada hospital, con el KD-Tree
        arbol = _arbol()
        nodos, distancias, lats, lons = [], [], [], []
        for x, y in zip(df["x"], df["y"]):
            nodo, dist = arbol.vecino_mas_cercano(x, y)
            lat, lon = datos.xy_a_latlon(x, y)
            nodos.append(nodo)
            distancias.append(dist)
            lats.append(lat)
            lons.append(lon)
        df["lat"] = lats
        df["lon"] = lons
        df["nodo"] = nodos
        df["distancia_nodo_m"] = distancias

        # Para distinguir los "sin nombre" en el mapa se les pone su calle
        nombres = []
        for nombre, nodo in zip(df["nombre"], df["nodo"]):
            calle = _calle_de_nodo(nodo) if "sin nombre" in nombre else None
            nombres.append(f"{nombre} ({calle})" if calle else nombre)
        df["nombre"] = nombres

        df.to_csv(ARCHIVO_HOSPITALES, index=False, encoding="utf-8")

    _HOSPITALES = df
    return _HOSPITALES


# ---------- Voronoi ----------

def construir_voronoi():
    """
    Una region por hospital (mismo orden que cargar_hospitales()),
    recortada al area de estudio.

    Las regiones de la orilla son infinitas. Para cerrarlas se agregan 4
    puntos falsos muy lejos del mapa; asi todas las regiones reales quedan
    cerradas y luego se recortan con el contorno. Los falsos se descartan.
    """
    global _REGIONES, _REGIONES_PREP
    if _REGIONES is not None:
        return _REGIONES

    puntos = cargar_hospitales()[["x", "y"]].to_numpy()

    area = contorno()
    minx, miny, maxx, maxy = area.bounds
    lejos = 10 * max(maxx - minx, maxy - miny)
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    falsos = np.array([[cx - lejos, cy - lejos], [cx + lejos, cy - lejos],
                       [cx + lejos, cy + lejos], [cx - lejos, cy + lejos]])

    vor = Voronoi(np.vstack([puntos, falsos]))

    regiones = []
    for i in range(len(puntos)):
        vertices = vor.regions[vor.point_region[i]]
        regiones.append(Polygon(vor.vertices[vertices]).intersection(area))

    _REGIONES = regiones
    _REGIONES_PREP = [prep(r) for r in regiones]
    return _REGIONES


def hospital_de_region(x, y):
    """
    Recibe UTM. Regresa (indice, hospital, dentro_del_area).
    Un punto en la frontera entre dos regiones se queda con la primera.
    Fuera del mapa se usa el hospital mas cercano en linea recta, que es
    lo mismo que diria Voronoi sin recortar.
    """
    construir_voronoi()
    hospitales = cargar_hospitales()
    punto = Point(x, y)

    for i, region in enumerate(_REGIONES_PREP):
        if region.covers(punto):
            return i, hospitales.iloc[i].to_dict(), True

    distancias = np.hypot(hospitales["x"] - x, hospitales["y"] - y)
    i = int(distancias.idxmin())
    return i, hospitales.iloc[i].to_dict(), False


# ---------- Ruta ----------

def ruta_a_hospital(lat, lon, algoritmo=None, limite_s=60):
    """
    Ubicacion GPS -> hospital de su region -> ruta. Con algoritmo=None
    se usa el algoritmo por defecto de busquedas.py.
    """
    x, y = datos.latlon_a_xy(lat, lon)
    indice, hospital, dentro = hospital_de_region(x, y)
    nodo_usuario, distancia_usuario = _arbol().vecino_mas_cercano(x, y)

    if algoritmo is None:
        resultado = planear_ruta(nodo_usuario, int(hospital["nodo"]), limite_s=limite_s)
    else:
        resultado = planear_ruta(nodo_usuario, int(hospital["nodo"]),
                                 algoritmo=algoritmo, limite_s=limite_s)

    return {
        "hospital": hospital,
        "indice_hospital": indice,
        "dentro_del_area": dentro,
        "nodo_usuario": nodo_usuario,
        "distancia_usuario_nodo_m": distancia_usuario,
        "resultado": resultado,
    }


# ---------- Para dibujar (app.py y notebook) ----------

def regiones_latlon():
    """Cada region como lista de anillos (lat, lon), que es lo que pide Folium."""
    resultado = []
    for region in construir_voronoi():
        partes = getattr(region, "geoms", [region])   # Polygon o MultiPolygon
        anillos = [[datos.xy_a_latlon(x, y) for x, y in parte.exterior.coords]
                   for parte in partes if not parte.is_empty]
        resultado.append(anillos)
    return resultado


def coordenadas_ruta(camino):
    """
    Lista de nodos -> lista de (lat, lon). Usa la 'geometry' de cada arista
    para que las curvas de las calles no salgan como lineas rectas.
    """
    G = _grafo()
    if not camino:
        return []

    puntos = [(G.nodes[camino[0]]["x"], G.nodes[camino[0]]["y"])]
    for u, v in zip(camino, camino[1:]):
        aristas = G[u][v]
        clave = min(aristas, key=lambda k: aristas[k]["length"])   # igual que datos.costo
        geometria = aristas[clave].get("geometry")
        if geometria is not None:
            puntos.extend(list(geometria.coords)[1:])
        else:
            puntos.append((G.nodes[v]["x"], G.nodes[v]["y"]))

    return [datos.xy_a_latlon(x, y) for x, y in puntos]


if __name__ == "__main__":
    inicio = time.perf_counter()
    hospitales = cargar_hospitales()
    print(f"\nHospitales y clinicas: {len(hospitales)}")
    print(hospitales["tipo"].value_counts().to_string())

    regiones = construir_voronoi()
    area_total = sum(r.area for r in regiones)
    print(f"Regiones de Voronoi: {len(regiones)}")
    print(f"Suma de areas / area del mapa: {area_total / contorno().area:.4f}")   # debe ser 1

    info = ruta_a_hospital(*CENTRO)
    r = info["resultado"]
    print(f"\nDesde el Tec -> {info['hospital']['nombre']}")
    print(f"  termino: {r['termino']}  distancia: {r['costo_m']:.0f} m  "
          f"tiempo: {r['tiempo_s']:.3f} s  nodos expandidos: {r['nodos_expandidos']}")
    print(f"Tiempo total: {time.perf_counter() - inicio:.1f} s")
