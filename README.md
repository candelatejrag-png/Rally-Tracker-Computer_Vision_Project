# Volley Vision — Proyecto final de Visión por Ordenador I

Sistema de visión clásica (sin Deep Learning) para voleibol: **contador de toques en tiempo real con
la webcam del portátil**. Una persona da toques delante de la cámara y el sistema sigue el balón,
cuenta los toques seguidos, guarda la mejor racha y detecta cuándo se corta.

1. **Calibración** offline de la cámara con tablero de ajedrez y corrección de la distorsión del vídeo.
2. **Sistema de seguridad**: lee cuatro dorsales (1 o 2 dígitos) de uno en uno y valida la secuencia.
3. **Tracker** del balón con *bounding box*, distinguiendo detección real de posición predicha.
4. **Ampliaciones**: contador de toques seguidos con racha actual y mejor racha, motivo del fin de
   racha, escala px/m medida con la gravedad, rapidez del balón (px/s y km/h aproximados) y CSV de eventos.
5. **Salida**: vídeo anotado con estados, caja, rapidez, contadores y FPS de procesamiento incrustados.

> Estado: probado en persona con la webcam del portátil, en casa y en clase (ver «6. Resultados»).
> Los rangos de color del balón dependen de la luz: si en otra sala no se detecta bien, se ajustan
> en `config.py`.

---

## 1. Estructura

| Archivo | Qué hace |
|---|---|
| `config.py` | Todos los parámetros ajustables |
| `calibrate_camera.py` | Calibración offline con las fotos de `calibration/images/` (no incluidas) |
| `calibration_utils.py` | Carga la calibración y corrige la distorsión (`initUndistortRectifyMap` + `remap`) |
| `jersey_reader.py` | Lector de dorsales: Otsu, morfología, componentes conexas, agujeros, plantillas |
| `sequence_decoder.py` | Máquina de estados: confirma lecturas, memoriza 4, valida, resetea |
| `ball_tracker.py` | Detección (MOG2 + color HSV + forma) y seguimiento (Kalman) |
| `speed_estimator.py` | Rapidez en px/s con tiempos de fotograma, suavizado |
| `event_detector.py` | Toques seguidos, botes, fin de racha y mejor racha. CSV |
| `overlay.py` | Todo lo que se dibuja en pantalla |
| `video_io.py` | Cámara/vídeo, tiempos de fotograma, grabación, medidor de FPS |
| `main.py` | Programa principal |

Los bloques de código más específicos están marcados con `NEW` y comentados: explican el problema
que resuelven, los parámetros y qué devuelve cada función de librería.

## 2. Instalación (Windows)

```powershell
cd volley_vision_toques
py -3 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```


## 3. Uso paso a paso

### 3.1 Calibrar la cámara

Las fotos del tablero no se incluyen en el repositorio; sí los resultados
(`calibration.npz`, `calibration.json` y `results/`). 

El script carga las imágenes y aplica `cv2.findChessboardCorners()` → `cv2.cornerSubPix()` →
`cv2.drawChessboardCorners()` → puntos 3D del tablero → `cv2.calibrateCamera()`. Imprime la matriz
intrínseca, los coeficientes de distorsión y el RMS, y guarda:

* `calibration/calibration.npz`: intrínsecos, distorsión, RMS y resolución de calibración (lo carga `main.py`);
* `calibration/calibration.json`: los mismos valores, en formato legible;
* `calibration/results/corners_0.png` y `corners_1.png`: dos fotos con las esquinas dibujadas.

Después imprime unas **comprobaciones de sentido físico** y avisa si algo no cuadra: campo de visión
(una webcam o un móvil ven 50–90° en horizontal), fx ≈ fy, punto principal cerca del centro,
coeficientes de distorsión pequeños, distancia del tablero, inclinación de las vistas y zonas de la
imagen cubiertas. Un RMS bajo **no basta**: con todas las fotos de frente se puede obtener RMS < 0,3 px
con parámetros absurdos. También guarda `results/undistorted_0.png` (original y corregida, lado a lado).

`main.py` corrige cada fotograma con mapas de corrección calculados una sola vez y `cv2.remap`. Si el
vídeo tiene otra resolución con la misma proporción, reescala la matriz intrínseca; si la proporción
cambia, avisa (hay que recalibrar).

### 3.2 Configurar la secuencia

En `config.py` → `SequenceConfig.valid_sequence = (7, 12, 4, 10)`, o por línea de comandos:

```powershell
python main.py --sequence 7 12 4 10
```

### 3.3 Ejecutar

```powershell
python main.py                                   # webcam 0: dorsales y después contador de toques
python main.py --skip-security                   # directo al contador (para practicar)
python main.py --camera 1 --width 1280 --height 720       # elegir cámara y resolución (por defecto: 0 y 1280x720) 
python main.py --video clips\toques.mp4 --skip-security   # repetir pruebas con un vídeo grabado
```

Colocación para los toques: portátil fijo, a 2–3 m, que se vea algo de
espacio sobre la cabeza. **Antes de empezar, haz clic en la ventana a la altura del suelo** (o de las
rodillas si no se ve el suelo): por debajo de esa línea roja la racha se da por terminada. La
calibración se hizo a 1920×1080; a 1280×720 `Undistorter` reescala K automáticamente (misma
proporción 16:9).

Salidas: `output/demo.mp4` (vídeo anotado; `--record otra_ruta.mp4`, `--no-record`) y
`output/events.csv` (`--events otra_ruta.csv`).

Teclas: `q`/ESC salir · `r` reiniciar la secuencia · `n` poner a cero los contadores de toques ·
clic izquierdo: mover la línea del suelo · `d` ver máscaras y línea del suelo · `p` guardar las
imágenes de cada etapa en `output/stages/` · ESPACIO pausa.

No se usa modo espejo: invertiría los dorsales.

## 4. Hipótesis y cómo medir cada parámetro

| Hipótesis | Parámetro (`config.py`) | Cómo medirlo |
|---|---|---|
| Cámara fija (portátil apoyado) durante toda la sesión | — | Si se mueve, el fondo MOG2 deja de valer; no tocar el portátil 3–4 s al empezar |
| Una sola persona da toques, de frente a la cámara | — | Si hay más gente moviéndose, el tracker puede confundirse |
| El suelo se ve como una línea horizontal (o se toma la altura de las rodillas) | `floor_y`, `floor_tolerance` | Clic en la ventana a la altura del suelo |
| Balón conocido: Molten rojo, blanco y verde | `BallConfig.hsv_ranges`, `min_color_fraction`, `loose_sv_min`, `close_ksize` | Medir el HSV del balón en un fotograma con la luz de la sala (rojo bajo, rojo alto, verde) |
| Escala px/m desde la gravedad (curvatura de los vuelos libres) | `gravity_scale`, `gravity_window`, `gravity_min_fits` | Automático; hasta tener ajustes limpios se usa el diámetro del balón (21 cm) |
| El balón mide entre 4 y 90 px de radio en la imagen de proceso | `min_radius_px`, `max_radius_px`, `proc_width` | Con la escala conocida se usa `radius_frac_range` (0,28–1,35 del radio real) |
| El dorsal llena la región de lectura y contrasta con la tela | `JerseyConfig.roi`, `digit_polarity` | El dígito debe ocupar ≥ 28 % de la altura del recuadro |
| Las jugadoras se retiran entre lectura y lectura | `confirm_frames`, `release_frames` | Subirlos si hay lecturas falsas; bajarlos si resulta lento |

Consejos: buena luz de frente y sin lámparas en el encuadre (si no, la webcam baja la exposición y el
balón sale oscuro y movido); antiparpadeo a 50 Hz en los ajustes de la cámara; que en el toque más
alto el balón siga dentro de la imagen.

## 5. Cómo funciona cada módulo

### 5.1 Lector de dorsales

1. Recorte de la región → gris → suavizado gaussiano.
2. **Otsu**: umbral automático que separa dígito y tela aunque cambie la luz.
3. **Polaridad automática**: el borde de la región es tela; si sale blanco, se invierte la máscara. Así
   sirve para número claro sobre camiseta oscura y al revés.
4. Apertura y cierre morfológicos.
5. **Componentes conexas** y filtros geométricos: no tocar el borde, altura relativa, proporción,
   relleno; 1 o 2 manchas de la misma altura y en la misma línea.
6. **Agujeros del dígito** (topología): 8 → dos, 6 → uno abajo, 9 → uno arriba, 0 → uno en el centro,
   1-2-3-5-7 → ninguno. Solo se comparan plantillas compatibles.
7. **Template matching** (correlación normalizada) con puntuación mínima y margen sobre el segundo.
   Las plantillas las dibuja el programa al arrancar: los dígitos 0–9 con dos fuentes de OpenCV y
   dos grosores (40 plantillas).

### 5.2 Decodificador de secuencia

* Un número se acepta tras `confirm_frames` lecturas idénticas seguidas.
* Tras aceptarlo queda «desarmado» hasta que la región lleve `release_frames` fotogramas vacía: una
  jugadora que se queda delante cuenta una sola vez. Además se ignora un número igual al anterior.
* Con cuatro números: si coinciden con la secuencia → `UNLOCKED` (arranca el tracker); si no → `ERROR`,
  se muestra el aviso y se reinicia solo a los 3 s (o con `r`).

### 5.3 Detección y seguimiento del balón

* **Detección** (balón Molten rojo, blanco y verde), por dos rutas cuyos candidatos se juntan:
  * **Ruta A, color y movimiento:** máscara HSV de rojo (dos rangos, porque el tono rojo da la vuelta en
    0/180) y verde, combinada con la máscara de movimiento MOG2. El blanco no se busca por color (paredes,
    pizarras y camisetas también son blancas), así que los paneles blancos quedan como huecos que
    rellena un cierre morfológico.
  * **Ruta B, discos en movimiento:** un balón que se mueve es un disco completo en la máscara MOG2,
    paneles blancos incluidos. Se acepta si tiene al menos un 15 % de píxeles rojos o verdes, medidos con
    un umbral de saturación más bajo porque el desenfoque de movimiento hace que el balón se vea pálido.
  * En las dos rutas: contornos y filtros de radio, circularidad y elongación. El radio se toma del lado
    corto del rectángulo mínimo, que no depende del desenfoque de movimiento.
* **Arranque**: una pista solo nace tras 3 detecciones consecutivas alcanzables físicamente y que se
  hayan desplazado. Un objeto rojo o verde quieto nunca se convierte en «el balón».
* **Seguimiento**: Kalman `[x, y, vx, vy]` con `dt` real. Se elige el candidato más próximo a la
  predicción entre los que el balón puede alcanzar a `max_speed_mps`.
* **Manchas quietas**: no se siguen (en los toques el balón siempre se mueve, y los labios o la
  barbilla, del mismo rosa, quedan justo debajo del punto de contacto), salvo que estén sobre la
  trayectoria prevista (`still_on_path_frac`). Si la pista se queda «atascada» en un sitio
  (`stuck_window_s`), se suelta para volver a buscar el balón.
* **Pérdida y recuperación**: sin detección, la caja pasa a `PREDICTED` (naranja, fina). Si pasan
  `max_lost_s` (0,5 s) o la predicción sale del encuadre → `LOST`, no se dibuja nada y se vuelve a
  buscar en toda la imagen.

### 5.4 Rapidez

* **px/s**: pendiente de un ajuste por mínimos cuadrados de las posiciones **medidas** de los últimos
  0,10 s frente a sus **tiempos de fotograma**, y media móvil exponencial.
* Tiempos: en vídeo, `nº de fotograma / fps del archivo`; en cámara, el instante de captura
  (`time.perf_counter()`). Los **FPS de procesamiento** se miden aparte y solo indican rendimiento:
  si el programa va más lento, la rapidez medida no cambia.
* Sin al menos 3 observaciones reales en la ventana se muestra `--`. Las posiciones predichas no se usan.
* **km/h (aproximados)**: la escala px/m se mide con la **gravedad** (`GravityScale` en
  `ball_tracker.py`): en vuelo libre `y(t) = c + b·t + ½·g_px·t²`, así que se ajusta una parábola
  (`np.polyfit`) a las últimas posiciones y su curvatura es la gravedad vista en la imagen;
  `px_por_metro = g_px / 9,81`. Se usa la mediana de los ajustes limpios (sin huecos, con poco
  residuo y curvatura hacia abajo). No sirve el tamaño aparente del balón: solo se segmentan los
  paneles rojo y verde, y el radio sale ~1/3 del real. Lo que se obtiene es la **rapidez proyectada
  en el plano de imagen**, por eso se etiqueta `~km/h approx, image plane`.
* La rapidez es un ajuste sobre los últimos 0,10 s más un suavizado, así que describe el balón de hace
  ~2 fotogramas.
* Si se quiere una escala fija medida a mano: `fixed_px_per_m`.

### 5.5 Contador de toques

Señal: en vuelo libre la velocidad horizontal es constante y la vertical solo cambia por la gravedad.
Para cada muestra se compara la velocidad **después** con la velocidad **antes + g·Δt**. La diferencia
(«cambio no explicado») es casi cero en vuelo libre y grande si algo golpea el balón. Un pico mayor
que `touch_min_dv_mps` y que el 25 % de la rapidez es un contacto, que se clasifica así:

1. **Toque**: el balón **llega cayendo** (sobre todo en vertical) y **sale hacia arriba**
   (vy < −`keepup_min_up_mps`). Cada toque suma 1 a la racha. En lo alto del vuelo el cambio no
   explicado es ~0, así que no se cuenta como toque.
2. **Lanzamiento inicial**: sale hacia arriba pero no llegaba cayendo → no es toque.
3. **Fin de racha** (evento `STREAK_END` en el CSV, con el motivo y el número de toques):
   - `floor`: bajada→subida junto a la línea del suelo (también se registra un `BOUNCE`);
   - `below_floor`: el balón cruza la línea del suelo siguiendo su trayectoria (cámara que no ve el
     suelo); una detección suelta que aparece de golpe abajo no corta la racha;
   - `caught`: llegaba cayendo y casi se para (lo has cogido con las manos);
   - `lost`: balón sin ver más de `rally_end_lost_s` (2,5 s). Un toque alto que se sale un momento
     por arriba **no** corta la racha.
4. Se guarda la **mejor racha** de la sesión (tecla `n` para empezar otra).

| Caso | Qué hace el programa |
|---|---|
| Punto más alto de un vuelo | La gravedad lo explica → no hay evento |
| Oclusión breve en vuelo | Las muestras de después siguen la parábola → no hay evento |
| Toque con el balón tapado por las manos | Si la trayectoria cambia, se cuenta y se marca `after_occlusion` |
| Balón perdido y recuperado | Pista nueva: nunca se comparan puntos de pistas distintas |
| Salto del detector a otro objeto | Velocidad implícita > 12 m/s → se corta la trayectoria |
| Duplicados | Intervalo mínimo de 0,25 s entre eventos |

Los eventos aparecen con ~0,15 s de retraso (hacen falta 3 muestras posteriores), pero el tiempo
guardado en el CSV es el del contacto.

CSV: `event_id, type, time_s, frame, x_px, y_px, speed_before_px_s, speed_after_px_s, near_player, note`
(`near_player` es informativo: indica si había movimiento grande junto al balón).

Valores ajustados con nuestras grabaciones en `config.make_config()`.

## 6. Resultados

Pruebas en persona con la webcam del portátil:

| Prueba | Resultado |
|---|---|
| Calibración de la webcam (22 fotos del tablero, 1920×1080) | RMS 0,484 px; fx = 1201, fy = 1200; campo de visión 77° × 48° |
| Secuencia correcta de dorsales (7 → 12 → 4 → 10) | `UNLOCKED`, arranca el contador |
| Secuencia en orden incorrecto | `WRONG SEQUENCE`, el contador sigue bloqueado y se reinicia |
| Racha de toques de dedos en clase (`output/demo.mp4`) | 7 de 7 toques contados, sin toques falsos; fin de racha `caught` al coger el balón |
| Rendimiento en clase | Unos 30 FPS con la corrección de distorsión activada (el máximo de la webcam) |

Las imágenes de cada etapa del procesado en esa prueba están en `output/stages/`.

## 7. Futuros desarrollos

La idea original era seguir el balón en un **partido** (saques, toques por equipo, botes y contactos
con la red, con cámara fija en el pabellón).

## 8. Uso de asistentes de IA

Hemos utilizado Claude (Anthropic) como asistente en situaciones de programación y resolución de problemas. La idea, el diseño del sistema, el código, la calibración, las pruebas con la cámara real y
el ajuste de los parámetros son de las autoras.