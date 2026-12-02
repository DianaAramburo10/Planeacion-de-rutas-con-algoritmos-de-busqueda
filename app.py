"""
app.py
Persona 3 - Interfaz de la aplicacion (integracion de C1, C2 y C3).

Ejecutar con:
    streamlit run app.py

Pestanas:
  1. Planeador de rutas      (C2): clic en origen y destino, elegir algoritmo
  2. Servicio de emergencias (C3): regiones de Voronoi y ruta al hospital
  3. Nodo mas cercano        (C1): consulta al KD-Tree contra busqueda exhaustiva

El tema de colores esta en .streamlit/config.toml
"""

import time

import folium
import streamlit as st
from streamlit_folium import st_folium

import datos
import emergencias as em
from busquedas import ALGORITMOS, DEFECTO, planear_ruta


st.set_page_config(page_title="Rutas y emergencias · Guadalajara",
                   page_icon=":material/map:", layout="wide")


# --------------------------------------------------
# Estilo
# --------------------------------------------------

ZOOM_INICIAL = 13
ALTO_MAPA = 600

AZUL = "#1F5FAD"          # rutas y seleccion (mismo que el tema)
ROJO = "#B42318"          # hospitales y ruta de emergencia
NARANJA = "#D9822B"       # clinicas
VERDE = "#2E7D4F"         # origen
GRIS = "#5B6B7A"          # bordes y lineas auxiliares

# Tonos suaves para las regiones de Voronoi
PALETA_REGIONES = ["#8DB3D9", "#A8D5BA", "#F2C894", "#C9B6E4", "#F4A9A8",
                   "#9FD3D6", "#E6D49A", "#B8C4D6", "#D6B49A", "#A9C79A"]

NOMBRES_ALGORITMOS = {
    "bfs": "BFS (anchura)",
    "dfs": "DFS (profundidad)",
    "ucs": "UCS (costo uniforme)",
    "iddfs": "IDDFS (profundidad iterativa)",
    "bidireccional": "Bidireccional",
    "primero_el_mejor": "Primero el mejor",
    "a_estrella": "A*",
}

# Capas de fondo del mapa (gratuitas, sin clave de API). La primera es la
# que se ve al abrir; las demas se eligen en el selector del mapa.
CAPAS = {
    "Calles": ("OpenStreetMap", None),
    "Satélite": ("https://server.arcgisonline.com/ArcGIS/rest/services/"
                 "World_Imagery/MapServer/tile/{z}/{y}/{x}",
                 "Tiles &copy; Esri &mdash; Maxar, Earthstar Geographics"),
}


# --------------------------------------------------
# Carga (una sola vez por sesion del servidor)
# --------------------------------------------------

@st.cache_resource(show_spinner="Cargando grafo, KD-Tree, hospitales y Voronoi...")
def cargar_todo():
    G = em._grafo()
    arbol = em._arbol()
    hospitales = em.cargar_hospitales()
    regiones = em.regiones_latlon()
    contorno = [datos.xy_a_latlon(x, y)
                for x, y in em.contorno().exterior.coords]
    return G, arbol, hospitales, regiones, contorno


G, ARBOL, HOSPITALES, REGIONES, CONTORNO = cargar_todo()


# --------------------------------------------------
# Funciones de apoyo
# --------------------------------------------------

def nodo_cercano(lat, lon):
    """Ubicacion GPS -> (nodo, distancia a la calle en m) con el KD-Tree."""
    x, y = datos.latlon_a_xy(lat, lon)
    return ARBOL.vecino_mas_cercano(x, y)


def latlon_de_nodo(nodo):
    return datos.xy_a_latlon(G.nodes[nodo]["x"], G.nodes[nodo]["y"])


def mapa_base():
    """Mapa de OpenStreetMap, selector de capas y contorno del area."""
    mapa = folium.Map(location=em.CENTRO, zoom_start=ZOOM_INICIAL,
                      tiles=None, control_scale=True)
    for i, (nombre, (url, atribucion)) in enumerate(CAPAS.items()):
        folium.TileLayer(url, attr=atribucion, name=nombre, show=(i == 0),
                         max_zoom=19).add_to(mapa)
    folium.Polygon(CONTORNO, color=GRIS, weight=1.5, fill=False,
                   dash_array="6 6", tooltip="Área de estudio").add_to(mapa)
    return mapa


def terminar_mapa(mapa, clave):
    """Agrega el selector de capas y lo muestra; regresa el ultimo clic."""
    folium.LayerControl(position="topright", collapsed=True).add_to(mapa)
    return st_folium(mapa, key=clave, height=ALTO_MAPA,
                     use_container_width=True,
                     returned_objects=["last_clicked"])


def punto(mapa, lat_lon, color, texto, radio=7):
    """Marcador circular con borde blanco."""
    folium.CircleMarker(lat_lon, radius=radio, color="white", weight=2,
                        fill=True, fill_color=color, fill_opacity=1,
                        tooltip=texto).add_to(mapa)


def dibujar_ruta(mapa, camino, color=AZUL):
    coordenadas = em.coordenadas_ruta(camino)
    folium.PolyLine(coordenadas, color="white", weight=9,
                    opacity=0.9).add_to(mapa)                 # contorno
    folium.PolyLine(coordenadas, color=color, weight=5,
                    opacity=1).add_to(mapa)


def dibujar_tramo_a_pie(mapa, lat, lon, nodo):
    """Linea punteada entre el clic y el nodo de calle mas cercano."""
    folium.PolyLine([(lat, lon), latlon_de_nodo(nodo)], color=GRIS,
                    weight=2, dash_array="3 5").add_to(mapa)


def clic_nuevo(salida_mapa, clave):
    """
    Regresa (lat, lon) del ultimo clic solo si es distinto al que ya se
    proceso; asi un clic no se procesa dos veces cuando Streamlit
    vuelve a correr el script.
    """
    if not salida_mapa or not salida_mapa.get("last_clicked"):
        return None
    clic = (salida_mapa["last_clicked"]["lat"],
            salida_mapa["last_clicked"]["lng"])
    if st.session_state.get(clave) == clic:
        return None
    st.session_state[clave] = clic
    return clic


def mostrar_resultado(r):
    """Metricas del contrato de planear_ruta()."""
    if not r["termino"]:
        st.warning(f"La búsqueda no terminó dentro del tiempo límite "
                   f"({r['tiempo_s']:.1f} s, {r['nodos_expandidos']:,} nodos "
                   "expandidos).", icon=":material/timer_off:")
        return
    if r["camino"] is None:
        st.error("No existe una ruta entre esos puntos respetando el "
                 "sentido de las calles.", icon=":material/block:")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Distancia por calles", f"{r['costo_m'] / 1000:.2f} km")
    c2.metric("Tiempo de búsqueda", f"{r['tiempo_s'] * 1000:.1f} ms")
    c3.metric("Nodos expandidos", f"{r['nodos_expandidos']:,}")


def estado_punto(etiqueta, valor, color):
    """Renglon 'Origen: ...' del panel lateral."""
    if valor:
        texto = f"{valor[0]:.5f}, {valor[1]:.5f}"
    else:
        texto = "haz clic en el mapa"
    st.markdown(f"<span style='color:{color};font-weight:600'>●</span> "
                f"**{etiqueta}** &nbsp;<span style='color:{GRIS}'>{texto}"
                "</span>", unsafe_allow_html=True)


# --------------------------------------------------
# Interfaz
# --------------------------------------------------

# Menos espacio vacio arriba del titulo
st.markdown("<style>.block-container{padding-top:2.5rem}</style>",
            unsafe_allow_html=True)

st.title("Rutas y emergencias en Guadalajara", anchor=False)
st.caption(f"Red vial de OpenStreetMap · Tec de Monterrey campus Guadalajara, "
           f"radio de 10 km · {G.number_of_nodes():,} vértices · "
           f"{len(HOSPITALES)} hospitales y clínicas")

pestana_rutas, pestana_emergencias, pestana_nodo = st.tabs(
    ["Planeador de rutas", "Servicio de emergencias", "Nodo más cercano"])


# ---------- 1. Planeador de rutas ----------
with pestana_rutas:
    estado = st.session_state.setdefault(
        "rutas", {"origen": None, "destino": None, "resultado": None})

    col_mapa, col_panel = st.columns([3, 1], gap="large")

    with col_panel:
        estado_punto("Origen", estado["origen"], VERDE)
        estado_punto("Destino", estado["destino"], ROJO)
        st.write("")

        opciones = list(ALGORITMOS)
        algoritmo = st.selectbox(
            "Algoritmo", opciones, index=opciones.index(DEFECTO),
            format_func=lambda a: NOMBRES_ALGORITMOS.get(a, a)
            + (" · por defecto" if a == DEFECTO else ""))
        limite = st.slider("Tiempo límite (s)", 5, 60, 10)

        calcular = st.button("Calcular ruta", type="primary",
                             disabled=estado["destino"] is None,
                             use_container_width=True)
        if st.button("Limpiar", use_container_width=True):
            st.session_state["rutas"] = {"origen": None, "destino": None,
                                         "resultado": None}
            st.rerun()

        if calcular:
            o_nodo = nodo_cercano(*estado["origen"])[0]
            d_nodo = nodo_cercano(*estado["destino"])[0]
            with st.spinner("Buscando ruta..."):
                estado["resultado"] = (algoritmo, planear_ruta(
                    o_nodo, d_nodo, algoritmo=algoritmo, limite_s=limite))

    with col_mapa:
        mapa = mapa_base()
        if estado["resultado"]:
            _, r = estado["resultado"]
            if r["termino"] and r["camino"]:
                dibujar_ruta(mapa, r["camino"])
        for etiqueta, color in [("origen", VERDE), ("destino", ROJO)]:
            ubicacion = estado[etiqueta]
            if ubicacion:
                nodo, dist = nodo_cercano(*ubicacion)
                dibujar_tramo_a_pie(mapa, *ubicacion, nodo)
                punto(mapa, ubicacion, color,
                      f"{etiqueta.capitalize()} · a {dist:.0f} m de la calle")
        salida = terminar_mapa(mapa, "mapa_rutas")

    clic = clic_nuevo(salida, "clic_rutas")
    if clic:
        if estado["origen"] is None or estado["destino"] is not None:
            st.session_state["rutas"] = {"origen": clic, "destino": None,
                                         "resultado": None}
        else:
            estado["destino"] = clic
        st.rerun()

    if estado["resultado"]:
        alg, r = estado["resultado"]
        st.subheader(NOMBRES_ALGORITMOS[alg], anchor=False)
        mostrar_resultado(r)


# ---------- 2. Servicio de emergencias ----------
with pestana_emergencias:
    col_mapa, col_panel = st.columns([3, 1], gap="large")
    info = st.session_state.get("emergencia")

    with col_panel:
        st.caption("Haz clic donde ocurre la emergencia.")
        ver_regiones = st.toggle("Regiones de Voronoi", value=True)
        ver_clinicas = st.toggle("Clínicas", value=True)

        st.markdown(
            f"<span style='color:{ROJO}'>●</span> Hospital &nbsp;&nbsp;"
            f"<span style='color:{NARANJA}'>●</span> Clínica",
            unsafe_allow_html=True)

        if info:
            h = info["hospital"]
            tipo = "Hospital" if h["tipo"] == "hospital" else "Clínica"
            fuente = ("agregado manualmente" if h.get("fuente") == "manual"
                      else "OpenStreetMap")
            st.divider()
            st.subheader(h["nombre"], anchor=False)
            st.caption(f"{tipo} · {fuente}")
            if not info["dentro_del_area"]:
                st.warning("Ubicación fuera del área de estudio; se asignó "
                           "el hospital más cercano en línea recta.",
                           icon=":material/info:")
            r = info["resultado"]
            if r["termino"] and r["camino"]:
                st.metric("Distancia por calles", f"{r['costo_m'] / 1000:.2f} km")
                st.metric("A la calle más cercana",
                          f"{info['distancia_usuario_nodo_m']:.0f} m")
            else:
                mostrar_resultado(r)

    with col_mapa:
        mapa = mapa_base()
        asignado = info["indice_hospital"] if info else None

        if ver_regiones:
            for i, (anillos, hosp) in enumerate(zip(REGIONES,
                                                    HOSPITALES.itertuples())):
                elegido = (i == asignado)
                for anillo in anillos:
                    folium.Polygon(
                        anillo,
                        color=AZUL if elegido else "white",
                        weight=2.5 if elegido else 1,
                        fill=True,
                        fill_color=AZUL if elegido
                        else PALETA_REGIONES[i % len(PALETA_REGIONES)],
                        fill_opacity=0.25 if elegido else 0.35,
                        tooltip=hosp.nombre).add_to(mapa)

        if info:
            r = info["resultado"]
            if r["termino"] and r["camino"]:
                dibujar_ruta(mapa, r["camino"], color=ROJO)
            dibujar_tramo_a_pie(mapa, *info["clic"], info["nodo_usuario"])

        for i, hosp in enumerate(HOSPITALES.itertuples()):
            if hosp.tipo == "clinic" and not ver_clinicas and i != asignado:
                continue
            punto(mapa, (hosp.lat, hosp.lon),
                  ROJO if hosp.tipo == "hospital" else NARANJA, hosp.nombre,
                  radio=8 if i == asignado else 5)

        if info:
            punto(mapa, info["clic"], "#1F2933", "Emergencia", radio=8)

        salida = terminar_mapa(mapa, "mapa_emergencias")

    clic = clic_nuevo(salida, "clic_emergencias")
    if clic:
        resultado = em.ruta_a_hospital(*clic)
        resultado["clic"] = clic
        st.session_state["emergencia"] = resultado
        st.rerun()


# ---------- 3. Nodo más cercano ----------
with pestana_nodo:
    col_mapa, col_panel = st.columns([3, 1], gap="large")
    consulta = st.session_state.get("consulta_nodo")

    with col_panel:
        st.caption("Haz clic en cualquier punto para encontrar el vértice "
                   "del grafo más cercano.")
        if consulta:
            st.metric("Nodo (ID de OpenStreetMap)", str(consulta["nodo"]))
            st.metric("Distancia", f"{consulta['distancia']:.1f} m")
            st.caption(f"Lat/Lon {consulta['clic'][0]:.6f}, "
                       f"{consulta['clic'][1]:.6f}  \n"
                       f"UTM 13N x = {consulta['x']:,.1f} m, "
                       f"y = {consulta['y']:,.1f} m")
            st.divider()
            c1, c2 = st.columns(2)
            c1.metric("KD-Tree", f"{consulta['t_kd'] * 1000:.3f} ms")
            c2.metric("Exhaustiva", f"{consulta['t_ex'] * 1000:.2f} ms")
            if consulta["t_kd"] > 0:
                st.metric("Aceleración",
                          f"{consulta['t_ex'] / consulta['t_kd']:.0f}×")
            if not consulta["iguales"]:
                st.error("El KD-Tree y la búsqueda exhaustiva dieron nodos "
                         "distintos.", icon=":material/error:")

    with col_mapa:
        mapa = mapa_base()
        if consulta:
            dibujar_tramo_a_pie(mapa, *consulta["clic"], consulta["nodo"])
            punto(mapa, consulta["clic"], GRIS, "Ubicación consultada")
            punto(mapa, latlon_de_nodo(consulta["nodo"]), AZUL,
                  f"Nodo {consulta['nodo']}")
        salida = terminar_mapa(mapa, "mapa_nodo")

    clic = clic_nuevo(salida, "clic_nodo")
    if clic:
        x, y = datos.latlon_a_xy(*clic)
        t0 = time.perf_counter()
        nodo, dist = ARBOL.vecino_mas_cercano(x, y)
        t_kd = time.perf_counter() - t0
        t0 = time.perf_counter()
        nodo_ex, _ = ARBOL.busqueda_exhaustiva(x, y)
        t_ex = time.perf_counter() - t0
        st.session_state["consulta_nodo"] = {
            "clic": clic, "x": x, "y": y, "nodo": nodo, "distancia": dist,
            "t_kd": t_kd, "t_ex": t_ex, "iguales": nodo == nodo_ex}
        st.rerun()
