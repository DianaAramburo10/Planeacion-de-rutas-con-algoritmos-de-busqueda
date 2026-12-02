"""
KD-Tree (Persona 2): construccion por medianas, vecino mas cercano
y busqueda exhaustiva para comparar.
"""

import math
import time


class NodoKD:
    # Hoja: guarda punto e id. Nodo interno: guarda eje (0 = x, 1 = y) y division.
    def __init__(self, punto=None, id_nodo=None, eje=None, division=None):
        self.punto = punto
        self.id_nodo = id_nodo
        self.eje = eje
        self.division = division
        self.izquierda = None
        self.derecha = None

    def es_hoja(self):
        return self.punto is not None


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
        # Se ordena una sola vez por x y por y; cada nivel solo reparte
        # estas listas, asi no hay que volver a ordenar (O(n log n) total).
        orden_x = sorted(elementos, key=lambda e: e[0][0])
        orden_y = sorted(elementos, key=lambda e: e[0][1])
        self.raiz = self.construir(orden_x, orden_y, 0)
        self.tiempo_construccion = time.perf_counter() - inicio

    def construir(self, orden_x, orden_y, profundidad):
        n = len(orden_x)
        if n == 0:
            return None
        if n == 1:
            punto, id_nodo = orden_x[0]
            return NodoKD(punto=punto, id_nodo=id_nodo)

        eje = profundidad % 2          # niveles pares: x, impares: y
        orden_actual = orden_x if eje == 0 else orden_y
        mitad = n // 2

        # Como en clase: n par -> promedio de los dos de en medio;
        # n impar -> el de en medio, que se va a la izquierda.
        if n % 2 == 0:
            mediana = (orden_actual[mitad - 1][0][eje] + orden_actual[mitad][0][eje]) / 2
            corte = mitad
        else:
            mediana = orden_actual[mitad][0][eje]
            corte = mitad + 1

        ids_izquierda = {e[1] for e in orden_actual[:corte]}

        # Filtrar conserva el orden de cada lista para el siguiente nivel
        izquierda_x = [e for e in orden_x if e[1] in ids_izquierda]
        derecha_x = [e for e in orden_x if e[1] not in ids_izquierda]
        izquierda_y = [e for e in orden_y if e[1] in ids_izquierda]
        derecha_y = [e for e in orden_y if e[1] not in ids_izquierda]

        nodo = NodoKD(eje=eje, division=mediana)
        nodo.izquierda = self.construir(izquierda_x, izquierda_y, profundidad + 1)
        nodo.derecha = self.construir(derecha_x, derecha_y, profundidad + 1)
        return nodo

    def vecino_mas_cercano(self, x, y):
        objetivo = (x, y)
        mejor_id = None
        mejor_distancia = float("inf")

        def buscar(nodo):
            nonlocal mejor_id, mejor_distancia
            if nodo is None:
                return

            if nodo.es_hoja():
                distancia = math.dist(objetivo, nodo.punto)
                # en empate gana el id menor, igual que en la exhaustiva
                if distancia < mejor_distancia or (
                        distancia == mejor_distancia and nodo.id_nodo < mejor_id):
                    mejor_distancia = distancia
                    mejor_id = nodo.id_nodo
                return

            diferencia = objetivo[nodo.eje] - nodo.division
            if diferencia <= 0:
                cercana, lejana = nodo.izquierda, nodo.derecha
            else:
                cercana, lejana = nodo.derecha, nodo.izquierda

            buscar(cercana)
            # Poda: si la linea de division esta mas lejos que el mejor
            # encontrado, del otro lado no puede haber nada mas cerca.
            if abs(diferencia) <= mejor_distancia:
                buscar(lejana)

        buscar(self.raiz)
        return mejor_id, mejor_distancia

    def busqueda_exhaustiva(self, x, y):
        objetivo = (x, y)
        mejor_id = None
        mejor_distancia = float("inf")

        for punto, id_nodo in zip(self.puntos, self.ids):
            distancia = math.dist(objetivo, punto)
            if distancia < mejor_distancia or (
                    distancia == mejor_distancia and id_nodo < mejor_id):
                mejor_distancia = distancia
                mejor_id = id_nodo

        return mejor_id, mejor_distancia


def construir_desde_grafo(G):
    puntos = [(d["x"], d["y"]) for _, d in G.nodes(data=True)]
    ids = list(G.nodes)
    return KDTree(puntos, ids)


if __name__ == "__main__":
    from datos import cargar_grafo, latlon_a_xy

    G = cargar_grafo()
    arbol = construir_desde_grafo(G)
    print(f"\nPuntos: {len(arbol.puntos)}  Construccion: {arbol.tiempo_construccion:.6f} s")

    lat, lon = 20.7337478, -103.454085      # Tec de Monterrey GDL
    x, y = latlon_a_xy(lat, lon)
    print(f"Tec GDL: ({lat}, {lon}) -> x = {x:.4f}, y = {y:.4f}")

    inicio = time.perf_counter()
    id_kd, dist_kd = arbol.vecino_mas_cercano(x, y)
    tiempo_kd = time.perf_counter() - inicio

    inicio = time.perf_counter()
    id_ex, dist_ex = arbol.busqueda_exhaustiva(x, y)
    tiempo_ex = time.perf_counter() - inicio

    print(f"\nKD-Tree:    {id_kd}  {dist_kd:.6f} m  {tiempo_kd:.9f} s")
    print(f"Exhaustiva: {id_ex}  {dist_ex:.6f} m  {tiempo_ex:.9f} s")

    if id_kd == id_ex and math.isclose(dist_kd, dist_ex):
        print("Ambas busquedas coinciden.")
    else:
        print("ERROR: Los resultados son diferentes.")
    if tiempo_kd > 0:
        print(f"Factor de aceleracion: {tiempo_ex / tiempo_kd:.2f}x")
