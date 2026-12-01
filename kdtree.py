
"""
- Busqueda optimizada de vertices.

Construccion de KD-Tree por medianas,
busqueda del vecino mas cercano y busqueda exhaustiva.
"""

import math
import time


# --------------------------------------------------
# 1. Nodo del KD-Tree
# --------------------------------------------------

class NodoKD:

    def __init__(
        self,
        punto=None,
        id_nodo=None,
        eje=None,
        division=None
    ):

        self.punto = punto
        self.id_nodo = id_nodo
        self.eje = eje
        self.division = division

        self.izquierda = None
        self.derecha = None

    def es_hoja(self):

        return self.punto is not None


# --------------------------------------------------
# 2. Construccion del KD-Tree
# --------------------------------------------------

class KDTree:

    def __init__(self, puntos, ids):

        self.puntos = list(puntos)
        self.ids = list(ids)

        if len(self.puntos) != len(self.ids):
            raise ValueError("Los puntos e IDs deben coincidir.")

        if not self.puntos:
            raise ValueError("El conjunto de puntos esta vacio.")

        if len(set(self.ids)) != len(self.ids):
            raise ValueError("Los IDs deben ser unicos.")

        inicio = time.perf_counter()

        elementos = list(zip(self.puntos, self.ids))

        # Ordenamientos iniciales por cada dimension

        orden_x = sorted(
            elementos,
            key=lambda elemento: elemento[0][0]
        )

        orden_y = sorted(
            elementos,
            key=lambda elemento: elemento[0][1]
        )

        self.raiz = self.construir(
            orden_x,
            orden_y,
            0
        )

        self.tiempo_construccion = (
            time.perf_counter() - inicio
        )


    def construir(self, orden_x, orden_y, profundidad):

        n = len(orden_x)

        if n == 0:
            return None

        # Caso base: nodo hoja

        if n == 1:

            punto, id_nodo = orden_x[0]

            return NodoKD(
                punto=punto,
                id_nodo=id_nodo
            )

        # Alternar entre X y Y

        eje = profundidad % 2

        if eje == 0:
            orden_actual = orden_x
        else:
            orden_actual = orden_y

        mitad = n // 2

        #calcular la mediana
        if n % 2 == 0:
            valor1 = orden_actual[mitad - 1][0][eje]
            valor2 = orden_actual[mitad][0][eje]
            mediana = (valor1 + valor2) / 2
            corte = mitad

        else:

            mediana = orden_actual[mitad][0][eje]

            corte = mitad + 1

        # Identificar los elementos de la rama izquierda

        ids_izquierda = {
            elemento[1]
            for elemento in orden_actual[:corte]
        }

        # Conservar los ordenamientos originales

        izquierda_x = [
            elemento for elemento in orden_x
            if elemento[1] in ids_izquierda
        ]

        derecha_x = [
            elemento for elemento in orden_x
            if elemento[1] not in ids_izquierda
        ]

        izquierda_y = [
            elemento for elemento in orden_y
            if elemento[1] in ids_izquierda
        ]

        derecha_y = [
            elemento for elemento in orden_y
            if elemento[1] not in ids_izquierda
        ]

        # Nodo interno: almacena la division

        nodo = NodoKD(
            eje=eje,
            division=mediana
        )

        # Construir recursivamente los subarboles

        nodo.izquierda = self.construir(
            izquierda_x,
            izquierda_y,
            profundidad + 1
        )

        nodo.derecha = self.construir(
            derecha_x,
            derecha_y,
            profundidad + 1
        )

        return nodo


    # --------------------------------------------------
    # 3. Busqueda del vecino mas cercano
    # --------------------------------------------------

    def vecino_mas_cercano(self, x, y):

        objetivo = (x, y)

        mejor_id = None
        mejor_distancia = float("inf")

        def buscar(nodo):

            nonlocal mejor_id, mejor_distancia

            if nodo is None:
                return

            # Evaluar la distancia en los nodos hoja

            if nodo.es_hoja():

                distancia = math.dist(
                    objetivo,
                    nodo.punto
                )

                if (
                    distancia < mejor_distancia
                    or (
                        distancia == mejor_distancia
                        and nodo.id_nodo < mejor_id
                    )
                ):

                    mejor_distancia = distancia
                    mejor_id = nodo.id_nodo

                return

            # Distancia respecto a la linea divisoria

            diferencia = (
                objetivo[nodo.eje] - nodo.division
            )

            # Determinar la rama mas cercana

            if diferencia <= 0:

                rama_cercana = nodo.izquierda
                rama_lejana = nodo.derecha

            else:

                rama_cercana = nodo.derecha
                rama_lejana = nodo.izquierda

            # Explorar primero la rama cercana

            buscar(rama_cercana)

            # Poda de regiones innecesarias

            if abs(diferencia) <= mejor_distancia:

                buscar(rama_lejana)

        buscar(self.raiz)

        return mejor_id, mejor_distancia


    # --------------------------------------------------
    # 4. Busqueda exhaustiva
    # --------------------------------------------------

    def busqueda_exhaustiva(self, x, y):

        objetivo = (x, y)

        mejor_id = None
        mejor_distancia = float("inf")

        for punto, id_nodo in zip(
            self.puntos,
            self.ids
        ):

            distancia = math.dist(
                objetivo,
                punto
            )

            if (
                distancia < mejor_distancia
                or (
                    distancia == mejor_distancia
                    and id_nodo < mejor_id
                )
            ):

                mejor_distancia = distancia
                mejor_id = id_nodo

        return mejor_id, mejor_distancia


# --------------------------------------------------
# 5. Construir KD-Tree desde el grafo
# --------------------------------------------------

def construir_desde_grafo(G):

    puntos = []
    ids = []

    for id_nodo, atributos in G.nodes(data=True):

        puntos.append(
            (atributos["x"], atributos["y"])
        )

        ids.append(id_nodo)

    return KDTree(puntos, ids)


# --------------------------------------------------
# 6. Pruebas con el mapa real
# --------------------------------------------------

if __name__ == "__main__":

    from datos import cargar_grafo, latlon_a_xy

    G = cargar_grafo()

    print("\n--- CONSTRUCCION DEL KD-TREE ---")

    arbol = construir_desde_grafo(G)

    print(f"Cantidad de puntos: {len(arbol.puntos)}")

    print(
        f"Tiempo de construccion: "
        f"{arbol.tiempo_construccion:.9f} segundos"
    )

    # Coordenadas del Tec de Monterrey GDL

    latitud = 20.7337478
    longitud = -103.454085

    x, y = latlon_a_xy(latitud, longitud)

    print("\n--- UBICACION DE PRUEBA ---")

    print("Tec de Monterrey campus Guadalajara")
    print(f"Latitud: {latitud}")
    print(f"Longitud: {longitud}")
    print(f"X: {x:.4f}")
    print(f"Y: {y:.4f}")

    # Busqueda KD-Tree

    inicio = time.perf_counter()

    id_kd, distancia_kd = arbol.vecino_mas_cercano(
        x, y
    )

    tiempo_kd = time.perf_counter() - inicio

    print("\n--- BUSQUEDA KD-TREE ---")

    print(f"ID encontrado: {id_kd}")
    print(f"Distancia: {distancia_kd:.6f} metros")
    print(f"Tiempo: {tiempo_kd:.9f} segundos")

    # Busqueda exhaustiva

    inicio = time.perf_counter()

    id_ex, distancia_ex = arbol.busqueda_exhaustiva(
        x, y
    )

    tiempo_ex = time.perf_counter() - inicio

    print("\n--- BUSQUEDA EXHAUSTIVA ---")

    print(f"ID encontrado: {id_ex}")
    print(f"Distancia: {distancia_ex:.6f} metros")
    print(f"Tiempo: {tiempo_ex:.9f} segundos")

    # Validacion de resultados

    print("\n--- VALIDACION ---")

    if (
        id_kd == id_ex
        and math.isclose(distancia_kd, distancia_ex)
    ):

        print("Ambas busquedas coinciden.")

    else:

        print("ERROR: Los resultados son diferentes.")

    if tiempo_kd > 0:

        aceleracion = tiempo_ex / tiempo_kd

        print(
            f"Factor de aceleracion: "
            f"{aceleracion:.2f}x"
        )
