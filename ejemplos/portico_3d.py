"""Pórtico espacial de un nivel con carga vertical y viento. Unidades: N, m, Pa."""

from estructural import Modelo

a, b, h = 6.0, 5.0, 3.5

m = Modelo()
m.material("concreto", E=25e9, nu=0.2)
m.seccion_rectangular("columna", 0.4, 0.4)
m.seccion_rectangular("viga", b=0.5, h=0.25)  # el peralte vertical es b (eje local z)

esquinas = [(0, 0), (a, 0), (a, b), (0, b)]
pies = [m.nodo(x, y, 0) for x, y in esquinas]
cabezas = [m.nodo(x, y, h) for x, y in esquinas]
for p, c in zip(pies, cabezas):
    m.viga(p, c, "concreto", "columna")
    m.apoyo(p, "fijo")
vigas = [m.viga(cabezas[i], cabezas[(i + 1) % 4], "concreto", "viga") for i in range(4)]
for v in vigas:
    m.carga_distribuida(v, (0, 0, -20e3))
for c in (cabezas[0], cabezas[3]):
    m.carga(c, fx=15e3)

r = m.resolver()
print(r.resumen())
for v in vigas:
    d = r.diagrama(v, 51)
    print(f"Viga {v}: My entre {d['My'].min() / 1e3:.1f} y {d['My'].max() / 1e3:.1f} kN·m")
