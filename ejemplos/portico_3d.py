"""Pórtico espacial de un nivel con carga vertical y viento. Unidades: N, m, Pa."""

from myonx import FrameModel

a, b, h = 6.0, 5.0, 3.5

m = FrameModel()
m.material("concreto", E=25e9, nu=0.2)
m.rectangular_section("columna", 0.4, 0.4)
m.rectangular_section("viga", b=0.5, h=0.25)  # el peralte vertical es b (eje local z)

esquinas = [(0, 0), (a, 0), (a, b), (0, b)]
pies = [m.node(x, y, 0) for x, y in esquinas]
cabezas = [m.node(x, y, h) for x, y in esquinas]
for p, c in zip(pies, cabezas):
    m.beam(p, c, "concreto", "columna")
    m.support(p, "fixed")
vigas = [m.beam(cabezas[i], cabezas[(i + 1) % 4], "concreto", "viga") for i in range(4)]
for v in vigas:
    m.distributed_load(v, (0, 0, -20e3))
for c in (cabezas[0], cabezas[3]):
    m.load(c, fx=15e3)

r = m.solve()
print(r.summary())
for v in vigas:
    d = r.diagram(v, 51)
    print(f"Viga {v}: My entre {d['My'].min() / 1e3:.1f} y {d['My'].max() / 1e3:.1f} kN·m")
