# Etapa 44.3.1 · Diagnóstico de rumbo y sesgos

Analiza una grabación AB43 por invocación. Esta extensión se instala junto a pi5_v5 y está preparada para MSCKF_VIO con V5 RC2 (73d189f). Usa el entorno de la V5 y su núcleo C++. No cambia el estimador instalado, el YAML, las grabaciones, la cámara, la IMU, los servicios ni el visor. No introduce ZARU.

## Instalación y prueba

Copia VINS_Etapa_44_3_1.zip en la raíz de MSCKF_VIO y ejecuta cada orden por separado. El ZIP solo contiene la nueva carpeta pi5_ab4431. Si existe una copia anterior de esa carpeta, apártala antes de extraer para no mezclar versiones.

```bash
vio
```

```bash
python -m zipfile -e VINS_Etapa_44_3_1.zip .
```

```bash
python -m pytest -q pi5_ab4431
```

Se esperan 20 casos superados. Incluyen una reproducción sintética temporal, una comparación con V5 y una referencia alterada que debe rechazarse. No se toca ninguna captura del usuario.

## Primero P09

Usa la carpeta de la captura original. El ZIP de diagnóstico estándar contiene los CSV pero carece de los píxeles y las lecturas IMU necesarios.

```bash
python -m pi5_ab4431 datos/p09_rc2_20261217_160226 --salida datos/P09_4431.zip
```

No se necesita parar ni arrancar servicios. El proceso consume CPU y disco durante la reproducción. Evita simultanearlo con una medición de rendimiento. Los milisegundos que imprime la sesión instrumentada incluyen el trabajo de diagnóstico. No representan la velocidad de captura en vivo.

La sesión debe confirmar «Trayectoria idéntica y estados verificados» y 1199 poses. Busca la línea final_30s. En la trayectoria P09 original hay 301 poses entre 89,850 y 119,834 s con pendiente de rumbo cercana a +0,02322 °/s. Esa cifra es una comprobación de la trayectoria, no una estimación independiente del sesgo del giróscopo.

El ZIP de salida se puede compartir directamente. No incluye imágenes, mapa, archivo AB43 ni configuración de red. Contiene información de movimiento y estados del estimador. Si ya existe, se detiene antes de procesar. Usa otro nombre con --salida para conservar las mediciones previas. Si omites --salida se crea un ZIP junto a la carpeta de la sesión.

## Comparaciones opcionales con P07 y P08

Estas sesiones utilizan su propia referencia cero437_acf04b3928. El programa selecciona la referencia histórica cuando está presente. No se aplican los tiempos de P09 a otras tomas.

```bash
python -m pi5_ab4431 datos/ab43_20261217_104021 --salida datos/P07_4431.zip
```

```bash
python -m pi5_ab4431 datos/p08_20261217_123831 --salida datos/P08_4431.zip
```

Si aparece una diferencia, conserva el mensaje y los datos originales. No repitas el movimiento físico. Una variación del código, calibración, bibliotecas o plataforma puede romper la igualdad binaria. El módulo está delimitado a sesiones con un único tramo y arranque en reposo. No reproduce órdenes UDP del usuario.

## Qué se comprueba

La reproducción usa las imágenes ya seleccionadas a 10 Hz, el orden AB43 y la sincronización de V3. V5 conserva 80 puntos, dos iteraciones, sesgo inicial del acelerómetro cero, detector temporal 2/5, giro puro y motor V4. Se omite la escritura de mapa. El módulo conserva la implementación del optimizador y observa el problema de la ventana justo antes del ajuste. El diagnóstico no realimenta sus cálculos visuales al estimador.

La salida se prepara en un directorio temporal. Se exige igualdad de todos los CSV de poses por SHA-256, además de recuentos, estados, desfase, timestamps, segmentos, pistas, puntos activos, iteraciones y decisiones de reposo. Se comprueba cada intervalo preintegrado frente a las marcas de las imágenes consecutivas. Solo entonces se publica el ZIP.

## Cómo leer el diagnóstico

| Archivo | Contenido |
| --- | --- |
| resumen.json | Sesión, huellas, poses, estados, decisiones de reposo y giro, resúmenes de los apoyos. |
| serie.csv | Una fila por resultado del estimador, incluido el degradado inicial. Sin filas mientras el filtro aún está esperando el arranque. |
| reposos.csv | Un registro por reposo continuo de al menos 2 s. Si el último dura 30 s o más, se añade final_30s, que se solapa con él. |
| huecos.csv | Intervalos IMU superiores a 7,5 ms de la referencia. Un hueco temporal no identifica por sí mismo un error eléctrico. |

### Serie por imagen

| Campos | Significado |
| --- | --- |
| sensor_ns, imu_ns, t_s, estado | Relojes originales, segundos desde la primera imagen registrada y estado V5. |
| roll_deg, pitch_deg, yaw_deg, yaw_cont_deg | Ángulos de R_w_i en convención ZYX. El rumbo continuo corrige el salto de ±180°. |
| p_m_*, v_m_s_* | Posición y velocidad en coordenadas del mundo. |
| bg_rad_s_*, ba_m_s2_* | Sesgos estimados por eje tras el ajuste. El sesgo del acelerómetro es residual a la calibración piloto. |
| dt_s, intervalos_imu, w_rad_s_* | Duración, subintervalos y velocidad angular medida media ponderada por duración en coordenadas IMU. Se usan los puntos medios realmente integrados, incluidos los extremos interpolados. |
| bg_pre_rad_s_*, wc_rad_s_* | Sesgo del estado anterior antes de optimizar y velocidad angular media tras restárselo. El primer fotograma carece de intervalo entre imágenes. |
| wc_vertical_dps | Proyección de la velocidad corregida en el eje Z del mundo mediante la orientación anterior. Aproximación útil en reposo. En general no equivale a la derivada de un ángulo de Euler. |
| yaw_pred_deg, dyaw_pred_deg, dyaw_ajuste_deg | Rumbo predicho antes del ajuste, incremento respecto a la estimación anterior y corrección de la ventana en grados. |
| candidato, zupt, giro_puro, sigma_v_nueva | Candidatura visual, reposo aceptado, giro puro y sigma de la nueva restricción lineal. La sigma queda vacía si no se añade restricción. |
| seguidos, puntos_3d, rechazados, coste, iteraciones | Pistas KLT, puntos de la optimización, rechazos, coste e iteraciones. |
| factores_imu, factores_visuales, anclas, factores_v0, otros_priores | Factores presentes antes de optimizar. Los visuales cuentan observaciones fuera del ancla incluidas en el problema, no necesariamente todas válidas tras cada iteración. Los factores de velocidad cero incluyen giro puro. |
| estados_opt, estados_finales, v0_finales, keyframe, marginalizacion | Tamaño antes y después, restricciones retenidas después de la decisión actual y gestión de fotogramas. Una ZUPT nueva entra en el siguiente ajuste si el fotograma permanece en la ventana. |
| ancla_ns, flujo_ancla_px, pistas_opticas, error_optico_px | Instante IMU de la primera imagen del reposo, flujo mediano, pistas conservadas y residuo angular aproximado en píxeles. |
| yaw_vins_ancla_deg, yaw_optico_deg | Giro VINS y giro obtenido de las imágenes desde la misma ancla. El dato óptico queda vacío cuando no se puede estimar. |

### Interpretación

Para cada imagen con intervalo anterior, el incremento de rumbo es la suma del incremento predicho y la corrección del optimizador. Se verifica esa igualdad en cada reposo. Se ajustan rectas por mínimos cuadrados frente al tiempo real a las series acumuladas. Con las mismas marcas, pendiente_pred_dps + pendiente_ajuste_dps = pendiente_vins_dps. Una pendiente positiva indica un aumento de rumbo en el convenio del proyecto. La predicción incluye la historia estimada de sesgos y orientación.

Para el contraste visual se sigue desde una imagen fija con Lucas-Kanade de ida y vuelta sin predicción inercial. Se ajusta la rotación de los rayos corregidos por distorsión y se transforma a ejes de la IMU. La orientación VINS inicial define los ejes mundiales. El contraste usa el mismo sensor de imagen y calibración. No constituye una referencia externa. La selección de reposos depende de ZUPT y puede incluir movimientos lentos.

Como criterio diagnóstico inicial se exigen 15 pistas, error de ida y vuelta inferior a 0,5 px, dispersión de rayos suficiente y residuo mediano de ajuste de hasta 1 px para resumir la pendiente óptica. Se requiere al menos un 80 % de cobertura tanto en número de imágenes como en duración. «Sin cobertura» no significa giro cero. Una traslación, vibraciones, baja textura, desenfoque o una escena móvil pueden sesgar la comparación.

- Si el giro óptico es casi nulo, la predicción acumula rumbo y el ajuste apenas lo corrige, contrasta la señal corregida y el sesgo del giroscopio. Es una razón para estudiar ZARU, sin concluir todavía que resolverá el problema.
- Si domina el ajuste, revisa los factores visuales, los priores y las marginalizaciones antes de cambiar el modelo de la IMU.
- Si el giro óptico acompaña a VINS con cobertura suficiente, considera movimiento físico o una limitación del modelo visual. No fuerces velocidad angular nula en esa situación.

La validación de P09 con entrada real queda pendiente de ejecutar en el equipo que contiene entrada.ab43. El ZIP histórico por sí solo permite medir la pendiente VINS, pero no recuperar las variables internas.

**Commit sugerido** — Etapa 44.3.1 — Añade diagnóstico offline de rumbo, sesgos y factores de ventana con contraste visual y verificación de equivalencia de V5 RC2.
