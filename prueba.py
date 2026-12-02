from datos import cargar_grafo_conexo, latlon_a_xy
from kdtree import construir_desde_grafo
import busquedas as B

G = cargar_grafo_conexo()
arbol = construir_desde_grafo(G)

# Tec de Monterrey campus Guadalajara
x1, y1 = latlon_a_xy(20.7347699, -103.4550791)

# Plaza Real Center
x2, y2 = latlon_a_xy(20.7321368, -103.4294868)

origen, _ = arbol.vecino_mas_cercano(x1, y1)
destino, _ = arbol.vecino_mas_cercano(x2, y2)

print("Nodo origen:", origen)
print("Nodo destino:", destino)

for alg in B.ALGORITMOS:
    r = B.planear_ruta(origen, destino, alg, limite_s=10)
    print(alg, r["termino"], r["costo_m"], r["nodos_expandidos"], round(r["tiempo_s"], 3))