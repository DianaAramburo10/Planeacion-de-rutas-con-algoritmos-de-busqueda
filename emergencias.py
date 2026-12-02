"""
emergencias.py
Persona 3 - Servicio de emergencias (Componente 3).

Dada una ubicacion en el mapa, encuentra el hospital que le corresponde
segun el diagrama de Voronoi de los hospitales y calcula la ruta hacia el.

Depende de:
  datos.py      (P2): cargar_grafo_conexo(), latlon_a_xy(), xy_a_latlon()
  kdtree.py     (P2): construir_desde_grafo(), vecino_mas_cercano()
  busquedas.py  (P1): planear_ruta()

Funciones principales:
  cargar_hospitales()        hospitales y clinicas con su nodo del grafo
  construir_voronoi()        regiones de Voronoi recortadas al area del mapa
  hospital_de_region(x, y)   hospital al que pertenece un punto UTM
  ruta_a_hospital(lat, lon)  ruta desde una ubicacion GPS a su hospital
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


# --------------------------------------------------
# Configuracion
# --------------------------------------------------

# Mismo centro y radio que el grafo de P2
CENTRO = (20.7347699, -103.4550791)          # Tec de Monterrey campus GDL
# OSM marca los hospitales con amenity=* y/o healthcare=*; se piden las dos
# (un lugar entra si tiene cualquiera de ellas).
ETIQUETAS = {"amenity": ["hospital", "clinic"],
             "healthcare": ["hospital", "clinic"]}

# Hospitales que no aparecen en OpenStreetMap y se agregan a mano.
# Coordenadas tomadas de Google Maps (clic derecho sobre el lugar ->
# copiar las coordenadas). tipo: "hospital" o "clinic".
HOSPITALES_MANUALES = [
    {"nombre": "50 Doctors Zapopan", "tipo": "hospital",
     "lat": 20.731199, "lon": -103.4522745},
    {"nombre": "Hospital Ángeles Andares", "tipo": "hospital",
     "lat": 20.704201, "lon": -103.415126},
]

ARCHIVO_HOSPITALES = Path(__file__).resolve().parent / "hospitales.csv"

# Dos lugares a menos de esta distancia se consideran el mismo (en OSM a
# veces aparece el edificio y un punto, o el mismo hospital con dos
# nombres, p. ej. "Hospital Regional ISSSTE" y "Dr. Valentin Gomez Farias").
DISTANCIA_DUPLICADO_M = 100

# Lugares que OSM marca como hospital/clinic pero no atienden emergencias.
# Se revisaron a mano en hospitales.csv; se documenta en el reporte.
NO_EMERGENCIAS = [
    "Aloe Home Spa",
    "Centro Integral del Masaje",
    "Orbapie podólogo",
    "Sigue Fisioterapia Efectiva Centro Acuático",
    "Alphabiotico",
    "Esclerosis Múltiple Jalisco A.C.",
    "Centro de Cirugía Plástica Estética y Reconstructiva de Occidente",
]


# --------------------------------------------------
# Variables globales (se calculan una sola vez)
# --------------------------------------------------

_G = None
_ARBOL = None
_HOSPITALES = None      # DataFrame de hospitales
_REGIONES = None        # lista de poligonos, uno por hospital
_REGIONES_PREP = None   # los mismos poligonos preparados (consultas rapidas)
_CONTORNO = None        # poligono del area de estudio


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
    """
    Area de estudio: casco convexo de los nodos del grafo conexo.
    Sirve para recortar las regiones infinitas de Voronoi.
    """
    global _CONTORNO
    if _CONTORNO is None:
        G = _grafo()
        puntos = [(d["x"], d["y"]) for _, d in G.nodes(data=True)]
        _CONTORNO = MultiPoint(puntos).convex_hull
    return _CONTORNO


# --------------------------------------------------
# 1. Hospitales
# --------------------------------------------------

def _tipo(fila):
    """hospital o clinic, segun amenity o, si no tiene, healthcare."""
    for campo in ["amenity", "healthcare"]:
        valor = fila.get(campo)
        if valor in ("hospital", "clinic"):
            return valor
    return "clinic"


def _nombre(fila):
    """
    Nombre del lugar. En OSM muchos lugares no tienen 'name' pero si
    otro campo con el nombre; se revisan en este orden. Si no hay
    ninguno, se usa el tipo en espanol.
    """
    for campo in ["name", "official_name", "alt_name", "operator", "brand"]:
        valor = fila.get(campo)
        if isinstance(valor, str) and valor.strip():
            return valor.strip()
    tipo = "Clínica" if _tipo(fila) == "clinic" else "Hospital"
    return f"{tipo} sin nombre"


def _descargar_hospitales():
    """
    Descarga hospitales y clinicas de OpenStreetMap (necesita internet).
    Regresa un DataFrame con nombre, tipo, x, y (UTM 13N).
    """
    gdf = ox.features_from_point(CENTRO, tags=ETIQUETAS, dist=datos.DISTANCIA)

    # Proyectar a UTM 13N; los edificios (poligonos) se reducen a su
    # centroide y los puntos se quedan igual.
    gdf = gdf.to_crs(datos.CRS)
    centroides = gdf.geometry.centroid

    filas = []
    for (_, fila), punto in zip(gdf.iterrows(), centroides):
        filas.append({
            "nombre": _nombre(fila),
            "tipo": _tipo(fila),
            "x": punto.x,
            "y": punto.y,
            "fuente": "osm",
        })

    for manual in HOSPITALES_MANUALES:
        x, y = datos.latlon_a_xy(manual["lat"], manual["lon"])
        filas.append({
            "nombre": manual["nombre"],
            "tipo": manual["tipo"],
            "x": x,
            "y": y,
            "fuente": "manual",
        })

    return pd.DataFrame(filas)


def _quitar_duplicados(df):
    """
    Voronoi falla si dos puntos generadores son iguales, y no tiene
    sentido tener dos regiones para el mismo lugar. Si dos puntos estan
    a menos de DISTANCIA_DUPLICADO_M se queda solo uno, con prioridad:
      1. agregado a mano antes que OSM (se reviso en Google Maps)
      2. tipo hospital antes que clinic
      3. con nombre antes que "sin nombre"
      4. el nombre mas largo (suele ser el mas completo)
    """
    df = df.copy()
    df["_prioridad"] = [
        (fuente == "manual", tipo == "hospital",
         "sin nombre" not in nombre, len(nombre))
        for fuente, tipo, nombre in zip(df["fuente"], df["tipo"], df["nombre"])
    ]
    df = df.sort_values("_prioridad", ascending=False)

    conservar = []
    for _, fila in df.iterrows():
        repetido = any(
            np.hypot(fila["x"] - otra["x"], fila["y"] - otra["y"])
            < DISTANCIA_DUPLICADO_M
            for otra in conservar
        )
        if not repetido:
            conservar.append(fila)

    return (pd.DataFrame(conservar)
            .drop(columns="_prioridad")
            .sort_values(["tipo", "nombre"])
            .reset_index(drop=True))


def _calle_de_nodo(nodo):
    """Nombre de una calle que sale del nodo (para lugares sin nombre)."""
    G = _grafo()
    for _, _, datos_arista in G.edges(nodo, data=True):
        calle = datos_arista.get("name")
        if isinstance(calle, list):
            calle = calle[0]
        if isinstance(calle, str) and calle.strip():
            return calle.strip()
    return None


def cargar_hospitales(forzar_descarga=False):
    """
    Regresa un DataFrame con un renglon por hospital:
      nombre, tipo, x, y, fuente, lat, lon, nodo, distancia_nodo_m

    La primera vez descarga de OpenStreetMap y guarda hospitales.csv;
    las siguientes veces lee el CSV (igual que el .graphml), para que
    todo el equipo use exactamente los mismos hospitales.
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

        # Solo hospitales dentro del area de estudio
        area = prep(contorno())
        df = df[[area.contains(Point(x, y))
                 for x, y in zip(df["x"], df["y"])]].reset_index(drop=True)

        # Nodo vial mas cercano a cada hospital (KD-Tree de P2)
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

        # A los lugares sin nombre se les agrega la calle de su nodo
        nombres = []
        for nombre, nodo in zip(df["nombre"], df["nodo"]):
            calle = _calle_de_nodo(nodo) if "sin nombre" in nombre else None
            nombres.append(f"{nombre} ({calle})" if calle else nombre)
        df["nombre"] = nombres

        df.to_csv(ARCHIVO_HOSPITALES, index=False, encoding="utf-8")

    _HOSPITALES = df
    return _HOSPITALES


# --------------------------------------------------
# 2. Diagrama de Voronoi
# --------------------------------------------------

def construir_voronoi():
    """
    Construye una region de Voronoi por hospital, recortada al area
    de estudio. Regresa la lista de poligonos en el mismo orden que
    cargar_hospitales().

    Las regiones de los hospitales de la orilla son infinitas. Para
    cerrarlas se agregan 4 puntos "falsos" muy lejos del mapa: asi
    todas las regiones reales quedan finitas, y despues se recortan
    con el contorno. Los puntos falsos no forman parte del resultado.
    """
    global _REGIONES, _REGIONES_PREP

    if _REGIONES is not None:
        return _REGIONES

    hospitales = cargar_hospitales()
    puntos = hospitales[["x", "y"]].to_numpy()

    area = contorno()
    minx, miny, maxx, maxy = area.bounds
    lejos = 10 * max(maxx - minx, maxy - miny)
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    falsos = np.array([[cx - lejos, cy - lejos], [cx + lejos, cy - lejos],
                       [cx + lejos, cy + lejos], [cx - lejos, cy + lejos]])

    vor = Voronoi(np.vstack([puntos, falsos]))

    regiones = []
    for i in range(len(puntos)):
        indice_region = vor.point_region[i]
        vertices = vor.regions[indice_region]
        poligono = Polygon(vor.vertices[vertices])
        regiones.append(poligono.intersection(area))

    _REGIONES = regiones
    _REGIONES_PREP = [prep(r) for r in regiones]
    return _REGIONES


def hospital_de_region(x, y):
    """
    Entrada: coordenadas UTM (x, y).
    Salida: (indice, datos del hospital, dentro_del_area)

    - Si el punto cae en una region (o sobre su borde) regresa ese
      hospital. Un punto sobre el borde esta a la misma distancia de
      dos hospitales; se queda con la primera region que lo cubre.
    - Si el punto esta fuera del area de estudio, regresa el hospital
      mas cercano en linea recta (es lo que diria Voronoi sin recortar)
      y marca dentro_del_area = False.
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


# --------------------------------------------------
# 3. Ruta al hospital
# --------------------------------------------------

def ruta_a_hospital(lat, lon, algoritmo=None, limite_s=60):
    """
    Entrada: ubicacion del usuario en latitud y longitud.
    Salida: diccionario con el hospital, el nodo del usuario y el
    resultado de planear_ruta() (camino, costo_m, nodos_expandidos,
    tiempo_s, termino).

    Si algoritmo es None se usa el algoritmo por defecto de P1.
    """
    # 1. GPS -> UTM
    x, y = datos.latlon_a_xy(lat, lon)

    # 2. Hospital que le toca segun Voronoi
    indice, hospital, dentro = hospital_de_region(x, y)

    # 3. Nodo vial mas cercano al usuario (KD-Tree)
    nodo_usuario, distancia_usuario = _arbol().vecino_mas_cercano(x, y)

    # 4. Ruta desde el usuario hasta el nodo del hospital
    if algoritmo is None:
        resultado = planear_ruta(nodo_usuario, int(hospital["nodo"]),
                                 limite_s=limite_s)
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


# --------------------------------------------------
# 4. Ayudas para dibujar (app.py y notebook)
# --------------------------------------------------

def regiones_latlon():
    """
    Regresa, para cada hospital, la lista de anillos de su region en
    (lat, lon), que es lo que necesita Folium para dibujar poligonos.
    """
    resultado = []
    for region in construir_voronoi():
        partes = getattr(region, "geoms", [region])   # Polygon o MultiPolygon
        anillos = []
        for parte in partes:
            if parte.is_empty:
                continue
            anillos.append([datos.xy_a_latlon(x, y)
                            for x, y in parte.exterior.coords])
        resultado.append(anillos)
    return resultado


def coordenadas_ruta(camino):
    """
    Convierte una lista de nodos en una lista de (lat, lon) para Folium.
    Usa la forma real de cada calle (atributo 'geometry' de la arista),
    asi las curvas se dibujan bien y no como lineas rectas entre nodos.
    Entre aristas paralelas u->v se toma la de menor longitud, igual que
    datos.costo().
    """
    G = _grafo()
    if not camino:
        return []

    puntos = [(G.nodes[camino[0]]["x"], G.nodes[camino[0]]["y"])]
    for u, v in zip(camino, camino[1:]):
        aristas = G[u][v]
        clave = min(aristas, key=lambda k: aristas[k]["length"])
        geometria = aristas[clave].get("geometry")
        if geometria is not None:
            puntos.extend(list(geometria.coords)[1:])
        else:
            puntos.append((G.nodes[v]["x"], G.nodes[v]["y"]))

    return [datos.xy_a_latlon(x, y) for x, y in puntos]


# --------------------------------------------------
# Prueba rapida
# --------------------------------------------------

if __name__ == "__main__":
    inicio = time.perf_counter()
    hospitales = cargar_hospitales()
    print(f"\nHospitales y clinicas: {len(hospitales)}")
    print(hospitales["tipo"].value_counts().to_string())

    regiones = construir_voronoi()
    area_total = sum(r.area for r in regiones)
    print(f"Regiones de Voronoi: {len(regiones)}")
    print(f"Suma de areas / area del mapa: {area_total / contorno().area:.4f}")

    # Ubicacion de ejemplo: Tec de Monterrey campus GDL
    info = ruta_a_hospital(*CENTRO)
    r = info["resultado"]
    print(f"\nDesde el Tec -> {info['hospital']['nombre']}")
    print(f"  termino: {r['termino']}  distancia: {r['costo_m']:.0f} m  "
          f"tiempo: {r['tiempo_s']:.3f} s  nodos expandidos: "
          f"{r['nodos_expandidos']}")
    print(f"Tiempo total: {time.perf_counter() - inicio:.1f} s")
