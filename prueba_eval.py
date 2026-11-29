import evaluacion_rutas as E

p = E.elegir_parejas(n_por_rango=2, semilla=42)
print(p)

df = E.evaluar(p, repeticiones=2, limite_s=3)
print(E.resumen(df).round(3).to_string())

E.graficar(df, prefijo="prueba")