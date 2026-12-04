"""
Evaluacion de los algoritmos de busqueda (Persona 1).

Uso:  python evaluacion_rutas.py
"""
import numpy as np
import pandas as pd

import busquedas as B

# (nombre, minimo_m, maximo_m)
RANGOS = [("<1000 m", 0, 1000),
          ("1000-5000 m", 1000, 5000),
          (">5000 m", 5000, float("inf"))]
ORDEN_ALG = ["bfs", "dfs", "ucs", "iddfs", "bidireccional",
             "primero_el_mejor", "a_estrella"]


def elegir_parejas(n_por_rango=5, semilla=42, distancia_min_m=100):
    """
    n parejas (origen, destino) por rango de distancia EN LINEA RECTA.
    Cada pareja se revisa con A* para asegurar que hay ruta dirigida.
    """
    rng = np.random.default_rng(semilla)
    G = B._grafo()
    ids = np.array(list(G.nodes))
    xs = np.array([G.nodes[i]["x"] for i in ids])
    ys = np.array([G.nodes[i]["y"] for i in ids])

    filas = []
    for nombre, lo, hi in RANGOS:
        lo = max(lo, distancia_min_m)
        elegidas, intentos = 0, 0
        while elegidas < n_por_rango and intentos < 5000:
            intentos += 1
            k = rng.integers(len(ids))
            dist = np.hypot(xs - xs[k], ys - ys[k])
            candidatos = np.where((dist >= lo) & (dist < hi))[0]
            if len(candidatos) == 0:
                continue
            j = rng.choice(candidatos)
            o, d = int(ids[k]), int(ids[j])
            r = B.a_estrella(o, d, limite_s=120)
            if not r["termino"] or r["camino"] is None:
                continue                      # sin ruta: se descarta
            filas.append({"rango": nombre, "origen": o, "destino": d,
                          "dist_recta_m": float(dist[j])})
            elegidas += 1
        if elegidas < n_por_rango:
            print(f"AVISO: solo se hallaron {elegidas} parejas en {nombre}")
    return pd.DataFrame(filas)


def evaluar(parejas, repeticiones=3, limite_s=60, algoritmos=ORDEN_ALG):
    """
    Corre cada algoritmo en cada pareja. Si termina se repite y se promedia
    el tiempo; si no termina en limite_s se anota termino=False y ya no se
    repite. 'optimo' compara contra el costo de UCS, que siempre es el optimo.
    """
    filas = []
    for _, p in parejas.iterrows():
        o, d = int(p["origen"]), int(p["destino"])
        for alg in algoritmos:
            f = B.ALGORITMOS[alg]
            r = f(o, d, limite_s)
            tiempos = [r["tiempo_s"]]
            if r["termino"]:
                for _ in range(repeticiones - 1):
                    tiempos.append(f(o, d, limite_s)["tiempo_s"])
            filas.append({
                "rango": p["rango"], "origen": o, "destino": d,
                "dist_recta_m": p["dist_recta_m"], "algoritmo": alg,
                "termino": r["termino"],
                "tiempo_s": float(np.mean(tiempos)),
                "tiempo_std": float(np.std(tiempos)),
                "nodos_expandidos": r["nodos_expandidos"],
                "costo_m": r["costo_m"],
                "n_nodos_ruta": len(r["camino"]) if r["camino"] else None,
            })
        print(f"listo {p['rango']}: {o} -> {d}")

    df = pd.DataFrame(filas)
    ref = df[df.algoritmo == "ucs"].set_index(["origen", "destino"])["costo_m"]
    df["costo_ucs_m"] = [ref.get((o, d)) for o, d in zip(df.origen, df.destino)]
    df["optimo"] = (df.costo_m.notna() & df.costo_ucs_m.notna() &
                    ((df.costo_m - df.costo_ucs_m).abs() < 1e-6))
    df["sobrecosto_pct"] = (df.costo_m / df.costo_ucs_m - 1) * 100
    return df


def resumen(df):
    """Por rango y algoritmo: % que termino, tiempo, nodos y % optimo."""
    t = (df.groupby(["rango", "algoritmo"])
           .agg(terminaron=("termino", "mean"),
                tiempo_medio_s=("tiempo_s", "mean"),
                nodos_medios=("nodos_expandidos", "mean"),
                optimo=("optimo", "mean"),
                sobrecosto_medio_pct=("sobrecosto_pct", "mean"))
           .reset_index())
    t["algoritmo"] = pd.Categorical(t.algoritmo, ORDEN_ALG, ordered=True)
    t["rango"] = pd.Categorical(t.rango, [r[0] for r in RANGOS], ordered=True)
    return t.sort_values(["rango", "algoritmo"]).reset_index(drop=True)


def graficar(df, prefijo="rutas"):
    """Guarda tiempo y nodos por rango (barras, escala log) y tiempo vs distancia."""
    import matplotlib.pyplot as plt
    orden_r = [r[0] for r in RANGOS]
    res = resumen(df)

    for col, etiqueta, nombre in [
            ("tiempo_medio_s", "Tiempo medio (s, escala log)", "tiempo"),
            ("nodos_medios", "Nodos expandidos (escala log)", "nodos")]:
        piv = res.pivot(index="rango", columns="algoritmo", values=col)
        piv = piv.reindex(orden_r)[ORDEN_ALG]
        ax = piv.plot(kind="bar", logy=True, figsize=(9, 4.5), rot=0)
        ax.set_ylabel(etiqueta)
        ax.set_xlabel("Distancia en linea recta entre origen y destino")
        ax.set_title("Algoritmos de busqueda por rango de distancia")
        plt.tight_layout()
        plt.savefig(f"{prefijo}_{nombre}_por_rango.png", dpi=200)
        plt.close()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for alg in ORDEN_ALG:
        s = df[(df.algoritmo == alg) & df.termino]
        ax.scatter(s.dist_recta_m, s.tiempo_s, label=alg, s=22)
    ax.set_yscale("log")
    ax.set_xlabel("Distancia en linea recta (m)")
    ax.set_ylabel("Tiempo (s, escala log)")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{prefijo}_tiempo_vs_distancia.png", dpi=200)
    plt.close()



if __name__ == "__main__":
    parejas = elegir_parejas(n_por_rango=5, semilla=42)
    parejas.to_csv("parejas.csv", index=False)
    df = evaluar(parejas, repeticiones=3, limite_s=60)
    df.to_csv("resultados_rutas.csv", index=False)
    print(resumen(df).to_string())
    graficar(df)