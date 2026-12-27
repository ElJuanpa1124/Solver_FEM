# Solver_FEM
An open code FEM static strucutral software for student and research analisis

Motor de análisis estático lineal con barras y vigas en 2D y 3D, manejado con scripts de Python.

```
pip install -e ".[desarrollo]"
estructural --validar --detalle
estructural ejemplos/armadura_parametrica.py
pytest
```

- `Modelo("plano")`: armaduras y marcos en X-Y. `Modelo("emparrillado")`: estructura en X-Y cargada en Z. `Modelo()`: 3D.
- Usa cualquier sistema de unidades coherente (N, m, Pa o kN, m, kPa).
- El eje local `x` va del nodo i al j. `Iz` flexiona en el plano local x-y e `Iy` en el x-z. Si no das `eje_y`, el eje local `y` es horizontal.
- Las reacciones son las fuerzas del apoyo sobre la estructura.
