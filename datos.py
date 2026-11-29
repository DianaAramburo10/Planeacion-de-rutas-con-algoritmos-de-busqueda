"""
datos_stub.py -- SOLO PARA PRUEBAS mientras P2 entrega el datos.py real.

Imita el contrato de datos.py con un grafo sintetico (rejilla dirigida con
algunas calles de un solo sentido y aristas paralelas). Para usarlo:
    copia este archivo como datos.py en tu carpeta de pruebas.
NO lo uses para los resultados finales del reporte.
"""
import math
import random
import networkx as nx

_G = None


def cargar_grafo(n=60, paso=100.0, semilla=7):
    global _G
    if _G is not None:
        return _G
    rng = random.Random(semilla)
    G = nx.MultiDiGraph()
    idx = lambda i, j: i * n + j
    for i in range(n):
        for j in range(n):
            G.add_node(idx(i, j), x=j * paso, y=i * paso)

    def arista(u, v):
        d = math.dist((G.nodes[u]["x"], G.nodes[u]["y"]),
                      (G.nodes[v]["x"], G.nodes[v]["y"]))
        # length >= distancia recta  ->  heuristica admisible
        G.add_edge(u, v, length=d * rng.uniform(1.0, 1.3))
        if rng.random() < 0.05:           # arista paralela mas larga
            G.add_edge(u, v, length=d * 1.6)

    for i in range(n):
        for j in range(n):
            for di, dj in ((0, 1), (1, 0)):
                a, b = i, j
                c, d = i + di, j + dj
                if c < n and d < n:
                    u, v = idx(a, b), idx(c, d)
                    arista(u, v)
                    if rng.random() < 0.85:   # 15 % de calles de un sentido
                        arista(v, u)
    _G = G
    return G


def costo(u, v):
    """Longitud minima entre las aristas paralelas u->v."""
    return min(d["length"] for d in cargar_grafo()[u][v].values())


def distancia_recta(u, v):
    G = cargar_grafo()
    return math.dist((G.nodes[u]["x"], G.nodes[u]["y"]),
                     (G.nodes[v]["x"], G.nodes[v]["y"]))