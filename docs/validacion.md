# Reporte de validación

El programa compara sus resultados con soluciones exactas, casos publicados (NAFEMS) y ejemplos del libro de Kattan, *MATLAB Guide to Finite Elements*. Son 59 casos y 333 valores, y todos cumplen su tolerancia.

Para repetirlo: `estructural.exe --validar --detalle`. El detalle de cada valor está en [reporte_validacion.txt](../reporte_validacion.txt).

La diferencia es la mayor del caso, relativa a la referencia. En los ejemplos del libro incluye el redondeo de los valores impresos. Los valores cuya referencia es cero no entran en esa columna: se comparan con su propia tolerancia.

## Barras y vigas

| Caso | Valores | Mayor diferencia |
|---|---:|---:|
| Kattan 5.1: armadura plana | 9 | 2.5 % |
| Kattan 5.2: armadura plana con apoyo inclinado | 14 | 0.028 % |
| Kattan 6.1: armadura espacial | 15 | 5 % |
| Kattan 7.1: viga con carga puntual | 14 | 0.0064 % |
| Kattan 7.2: viga continua con carga distribuida | 15 | 0.9 % |
| Kattan 8.1: marco plano | 30 | 2.1 % |
| Kattan 8.2: marco plano con carga distribuida | 18 | 0.063 % |
| Kattan 9.1: emparrillado | 15 | 3 % |
| Kattan 10.1: marco espacial | 24 | 4.9 % |
| Exacta: voladizo con cortante y carga triangular | 3 | menos de 0.001 % |
| Exacta: viga simplemente apoyada, flecha y momento al centro | 3 | menos de 0.001 % |
| Exacta: viga empotrada y articulada | 3 | menos de 0.001 % |

## Sólidos

| Caso | Valores | Mayor diferencia |
|---|---:|---:|
| Kattan 15.1: placa con cinco tetraedros lineales | 30 | 12 % |
| Exacta: esfuerzo uniforme en malla irregular de tet4 | 4 | menos de 0.001 % |
| Exacta: esfuerzo uniforme en malla irregular de tet10 | 4 | menos de 0.001 % |
| Exacta: esfuerzo uniforme en malla irregular de hex8 | 4 | menos de 0.001 % |
| Exacta: esfuerzo uniforme en malla irregular de hex20 | 4 | menos de 0.001 % |
| Exacta: esfuerzo uniforme en malla irregular de pri6 | 4 | menos de 0.001 % |
| Exacta: esfuerzo uniforme en malla irregular de pri15 | 4 | menos de 0.001 % |
| Exacta: esfuerzo uniforme en malla irregular de pir5 | 4 | menos de 0.001 % |
| Exacta: esfuerzo uniforme en malla irregular de pir13 | 4 | menos de 0.001 % |
| Kattan 16.1 (enunciado): placa en tensión, un ladrillo | 4 | menos de 0.001 % |
| Voladizo a flexión con hexaedros lineales y cuadráticos, y tetraedros | 6 | 0.33 % |
| Lamé: tubo de pared gruesa con presión interior (hexaedros) | 3 | 0.79 % |
| Lamé: tubo girado 25° con apoyos sin fricción inclinados (tetraedros) | 3 | 0.14 % |
| Lamé: tubo casi incompresible, nu = 0.4999 (hexaedros lineales) | 2 | 0.23 % |
| NAFEMS LE10: placa gruesa elíptica con presión | 1 | 0.75 % |
| Barra a torsión con momento en la cara | 3 | 0.29 % |
| Barra de dos materiales con las caras unidas | 5 | menos de 0.001 % |
| Columna colgada con peso propio | 3 | menos de 0.001 % |
| Presión de agua sobre un muro (carga variable) | 2 | menos de 0.001 % |

## Térmicos y termoestructurales

| Caso | Valores | Mayor diferencia |
|---|---:|---:|
| Pared de dos materiales con convección en las dos caras | 4 | menos de 0.001 % |
| Tubo con temperaturas fijas en sus paredes | 2 | 0.019 % |
| NAFEMS T4: conducción con convección en dos caras | 1 | 0.15 % |
| Conductividad según la temperatura y calor generado | 4 | menos de 0.001 % |
| NAFEMS T3: transitorio con temperatura senoidal | 1 | 0.044 % |
| Placa que se enfría por convección, transitorio | 2 | menos de 0.001 % |
| Calor específico según la temperatura: se conserva la energía | 1 | menos de 0.001 % |
| Dilatación libre: se deforma sin esfuerzos | 8 | menos de 0.001 % |
| Barra empotrada en los extremos y calentada, con E según la temperatura | 2 | menos de 0.001 % |
| Barra con gradiente: temperatura calculada, E y dilatación según la temperatura | 1 | menos de 0.001 % |
| Tubo con gradiente radial: esfuerzos térmicos de Timoshenko | 2 | 0.46 % |
| Placa bimetálica calentada (Timoshenko) | 1 | 0.024 % |
| Convección natural: h según la diferencia de temperatura | 2 | menos de 0.001 % |
| Enfriamiento de un cubo pequeño por convección natural | 2 | 0.029 % |

## Métodos de malla

| Caso | Valores | Mayor diferencia |
|---|---:|---:|
| Exacta: temperatura lineal y dilatación libre con malla ordenada junto a tetraedros | 4 | menos de 0.001 % |
| Exacta: temperatura lineal y dilatación libre con malla automática | 4 | menos de 0.001 % |
| Exacta: temperatura lineal y dilatación libre con barrido con prismas | 4 | menos de 0.001 % |
| Exacta: temperatura lineal y dilatación libre con tetraedros frontal y HXT | 4 | menos de 0.001 % |
| Exacta: temperatura lineal y dilatación libre con cuadriláteros en una cara | 4 | menos de 0.001 % |
| Exacta: temperatura lineal y dilatación libre con capas delgadas | 4 | menos de 0.001 % |
| Exacta: temperatura lineal y dilatación libre con tetraedros divididos en hexaedros | 4 | menos de 0.001 % |
| Exacta: temperatura lineal y dilatación libre con sólidos mallados por separado | 4 | menos de 0.001 % |
| Lamé: medio tubo con barrido recto | 2 | 0.31 % |
| Lamé: medio tubo con barrido que gira 180° | 2 | 0.35 % |
| Lamé: medio tubo con capas junto a la presión | 2 | 0.099 % |
| Lamé: medio tubo con malla automática | 2 | 0.59 % |
| Lamé: medio tubo con tetraedros divididos en hexaedros | 2 | 0.16 % |
| Malla concentrada hacia una cara que se calienta de golpe | 1 | 0.19 % |

## Notas

- **Kattan 5.2:** los esfuerzos impresos de las barras 2, 4 y 6 no cumplen el equilibrio. La referencia de esas barras se calculó por equilibrio.
- **Kattan 16.1:** el libro llega a una matriz singular y descarta su resultado. La referencia es la solución exacta.
- **Ejemplos del libro con diferencias de 1 % a 12 %:** vienen del redondeo impreso. Por ejemplo, el libro da -4e-9 donde el programa obtiene -3.503e-9.
- En los demás casos de sólidos, la diferencia depende del tamaño de la malla usada en la prueba y baja al refinar.
