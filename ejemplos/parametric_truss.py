"""Pratt truss bridge defined by parameters. Units: N, m, Pa."""

from myonx import FrameModel

span, height, panels = 24.0, 4.0, 6  # change these values and run again
nodal_load = 50e3

m = FrameModel("plane")
m.material("steel", E=200e9, nu=0.3)
m.section("chord", A=0.006)
m.section("web", A=0.003)

d = span / panels
bottom = [m.node(i * d, 0) for i in range(panels + 1)]
top = [m.node(i * d, height) for i in range(1, panels)]

for chord in (bottom, top):
    for i, j in zip(chord, chord[1:]):
        m.truss(i, j, "steel", "chord")
m.truss(bottom[0], top[0], "steel", "chord")
m.truss(bottom[-1], top[-1], "steel", "chord")
for k, n in enumerate(top, start=1):
    m.truss(bottom[k], n, "steel", "web")
    if k < panels / 2:
        m.truss(n, bottom[k + 1], "steel", "web")
    elif k > panels / 2:
        m.truss(n, bottom[k - 1], "steel", "web")

m.support(bottom[0], "ux uy")
m.support(bottom[-1], "uy")
for n in bottom[1:-1]:
    m.load(n, fy=-nodal_load)

r = m.solve()
print(r.summary())
worst = max(m.elements, key=lambda e: abs(r.stress(e)))
print(f"\nHighest stress: member {worst}, {r.stress(worst) / 1e6:.1f} MPa")
