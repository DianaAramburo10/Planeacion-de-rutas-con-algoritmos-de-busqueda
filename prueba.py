import busquedas as B

for alg in B.ALGORITMOS:
    r = B.planear_ruta(0, 600, alg, limite_s=10)
    print(alg, r["termino"], r["costo_m"], r["nodos_expandidos"], round(r["tiempo_s"], 3))