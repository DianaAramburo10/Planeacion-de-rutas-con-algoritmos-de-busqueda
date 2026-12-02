"""
Planeador de rutas (Persona 1).

bfs, dfs, ucs, primero_el_mejor y a_estrella: SimpleAI con graph_search=True.
iddfs: SimpleAI (iterative_limited_depth_first).
bidireccional: implementacion propia.

Usa de datos.py: cargar_grafo_conexo(), costo(u, v), distancia_recta(u, v).
"""
import time
from collections import deque

from simpleai.search import (SearchProblem, breadth_first, depth_first,
                             uniform_cost, greedy, astar,
                             iterative_limited_depth_first)

import datos

DEFECTO = "a_estrella"      # se confirma con los resultados de la evaluacion
TIEMPO_LIMITE_S = 60

_G = None


def _grafo():
    global _G
    if _G is None:
        _G = datos.cargar_grafo_conexo()
    return _G


class TiempoAgotado(Exception):
    pass


class ProblemaRuta(SearchProblem):
    """
    Estado = id del nodo. Accion = nodo vecino al que se avanza.
    Costo = metros de la arista. h(n) = distancia en linea recta al destino.

    actions() se llama una vez por nodo expandido, por eso ahi se cuentan
    los expandidos y se revisa el tiempo limite. No se usa el 'viewer' de
    SimpleAI porque ordena la frontera en cada paso y distorsiona los tiempos.
    """

    def __init__(self, G, origen, destino, limite_s):
        super().__init__(initial_state=origen)
        self.G = G
        self.destino = destino
        self.expandidos = 0
        self._t_fin = time.perf_counter() + limite_s

    def actions(self, state):
        self.expandidos += 1
        if time.perf_counter() > self._t_fin:
            raise TiempoAgotado()
        return list(self.G.successors(state))

    def result(self, state, action):
        return action

    def cost(self, state, action, state2):
        return datos.costo(state, state2)

    def is_goal(self, state):
        return state == self.destino

    def heuristic(self, state):
        return datos.distancia_recta(state, self.destino)


def _costo_camino(camino):
    if not camino:
        return None
    return sum(datos.costo(a, b) for a, b in zip(camino, camino[1:]))


def _resultado(camino, termino, tiempo, expandidos):
    return {
        "camino": camino,
        "costo_m": _costo_camino(camino),
        "nodos_expandidos": expandidos,
        "tiempo_s": tiempo,
        "termino": termino,
    }


def _correr_simpleai(funcion, graph_search, origen, destino, limite_s):
    problema = ProblemaRuta(_grafo(), origen, destino, limite_s)
    t0 = time.perf_counter()
    try:
        nodo = funcion(problema, graph_search=graph_search)
        camino = [estado for _, estado in nodo.path()] if nodo else None
        termino = True
    except TiempoAgotado:
        camino, termino = None, False
    return _resultado(camino, termino, time.perf_counter() - t0, problema.expandidos)


def bfs(origen, destino, limite_s=TIEMPO_LIMITE_S):
    return _correr_simpleai(breadth_first, True, origen, destino, limite_s)


def dfs(origen, destino, limite_s=TIEMPO_LIMITE_S):
    return _correr_simpleai(depth_first, True, origen, destino, limite_s)


def ucs(origen, destino, limite_s=TIEMPO_LIMITE_S):
    return _correr_simpleai(uniform_cost, True, origen, destino, limite_s)


def primero_el_mejor(origen, destino, limite_s=TIEMPO_LIMITE_S):
    return _correr_simpleai(greedy, True, origen, destino, limite_s)


def a_estrella(origen, destino, limite_s=TIEMPO_LIMITE_S):
    return _correr_simpleai(astar, True, origen, destino, limite_s)


def iddfs(origen, destino, limite_s=TIEMPO_LIMITE_S):
    # Busqueda de ARBOL a proposito: con graph_search=True la DLS puede perder
    # soluciones (explored poda nodos que antes se alcanzaron mas profundo).
    # El limite de profundidad ya evita los ciclos infinitos.
    return _correr_simpleai(iterative_limited_depth_first, False,
                            origen, destino, limite_s)


def bidireccional(origen, destino, limite_s=TIEMPO_LIMITE_S):
    """
    Dos BFS que se turnan: una desde el origen con successors y otra desde
    el destino con predecessors (el grafo es dirigido). Para cuando un nodo
    nuevo de un lado ya lo vio el otro. Cada dict padres_* sirve de
    explored_set y de parents a la vez, como en la presentacion.
    """
    G = _grafo()
    t0 = time.perf_counter()
    t_fin = t0 + limite_s

    if origen == destino:
        return _resultado([origen], True, time.perf_counter() - t0, 0)

    frontera_f, frontera_b = deque([origen]), deque([destino])
    padres_f, padres_b = {origen: None}, {destino: None}
    expandidos = 0

    def expandir(frontera, padres, otros, vecinos):
        actual = frontera.popleft()
        for v in vecinos(actual):
            if v not in padres:
                padres[v] = actual
                if v in otros:
                    return v              # las dos busquedas se tocaron
                frontera.append(v)
        return None

    punto = None
    while frontera_f and frontera_b and punto is None:
        if time.perf_counter() > t_fin:
            return _resultado(None, False, time.perf_counter() - t0, expandidos)
        punto = expandir(frontera_f, padres_f, padres_b, G.successors)
        expandidos += 1
        if punto is None and frontera_b:
            punto = expandir(frontera_b, padres_b, padres_f, G.predecessors)
            expandidos += 1

    if punto is None:                      # se vacio una frontera: no hay ruta
        return _resultado(None, True, time.perf_counter() - t0, expandidos)

    # origen -> punto: se sigue padres_f hacia atras y se voltea
    mitad1, n = [], punto
    while n is not None:
        mitad1.append(n)
        n = padres_f[n]
    mitad1.reverse()
    # punto -> destino: padres_b ya apunta hacia el destino
    mitad2, n = [], padres_b[punto]
    while n is not None:
        mitad2.append(n)
        n = padres_b[n]

    return _resultado(mitad1 + mitad2, True, time.perf_counter() - t0, expandidos)


ALGORITMOS = {
    "bfs": bfs,
    "dfs": dfs,
    "ucs": ucs,
    "iddfs": iddfs,
    "bidireccional": bidireccional,
    "primero_el_mejor": primero_el_mejor,
    "a_estrella": a_estrella,
}


def planear_ruta(origen, destino, algoritmo=DEFECTO, limite_s=TIEMPO_LIMITE_S):
    """Regresa dict con camino, costo_m, nodos_expandidos, tiempo_s y termino."""
    if algoritmo not in ALGORITMOS:
        raise ValueError(f"Algoritmo desconocido: {algoritmo}. "
                         f"Opciones: {list(ALGORITMOS)}")
    return ALGORITMOS[algoritmo](origen, destino, limite_s)
