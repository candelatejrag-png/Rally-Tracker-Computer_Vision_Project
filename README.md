# Rally Tracker
 
**Contador de toques de voleibol en tiempo real con visión por ordenador clásica y acceso por dorsales.**
 
Proyecto final de *Visión por Ordenador I* · 3.º Ingeniería Matemática e IA (iMAT), grupo B · Universidad Pontificia Comillas ICAI · Curso 2026/27
**Autoras:** Gabriela Romero Martín · Candela Tejedo Raga
 
| 🎥 Vídeo de la demo | 📄 Memoria (PDF) |
|---|---|
| [video_rally_tracker.MOV](https://upcomillas-my.sharepoint.com/:v:/r/personal/202410840_alu_comillas_edu/Documents/video_rally_tracker.MOV?d=wd7d0087110b645a18b8db77119690464&csf=1&web=1&e=W7Rya7&isSPOFile=1&xsdata=MDV8MDJ8fGNhMDk3N2MwNmE5MjRkZTY4ZGMwMDhkZjUxZWE3MmI1fGJjZDI3MDFjYWE5YjRkMTJiYTIwZjNlM2I4MzA3MGMxfDB8MHw2MzkzMTk3Mzk0OTg2MDU2NTV8VW5rbm93bnxWR1ZoYlhOVFpXTjFjbWwwZVZObGNuWnBZMlY4ZXlKRFFTSTZJbFJsWVcxelgwRlVVRk5sY25acFkyVmZVMUJQVEU5R0lpd2lWaUk2SWpBdU1DNHdNREF3SWl3aVVDSTZJbGRwYmpNeUlpd2lRVTRpT2lKUGRHaGxjaUlzSWxkVUlqb3hNWDA9fDF8TDJOb1lYUnpMekU1T2pFNU5HUTNObUkzTFdVeE56a3RORFZoT0MwNU1XRTRMVE0xT0dJeE0yWTVObUUxWTE5allXSTRNelV3WlMwd05qWTFMVFJpWVRVdFlqYzBOUzB5WldRNFlUWTBZbVJpTm1WQWRXNXhMbWRpYkM1emNHRmpaWE12YldWemMyRm5aWE12TVRjNU5qTTNOekUwT0RBMU1nPT18MzEwOWU5MWNhNmZmNDU1NjJjOTQwOGRmNTFlYTcyYjV8Y2E2NWE1OGYyMGE3NGJhOWE4ZWI5MzFlNzZjODdhZWU%3D&sdata=L09wU2xCcTNxWkd6a012L2JIS3BmUmQxU28vdUVjOUNKbXBOTEJ1VGVQTT0%3D&ovuser=bcd2701c-aa9b-4d12-ba20-f3e3b83070c1%2C202407925%40alu.comillas.edu) | [Informe_Rally_Tracker.pdf](https://upcomillas-my.sharepoint.com/:b:/g/personal/202407925_alu_comillas_edu/IQB14Tu2NwogRa0ujSIq-J0FAfZKYlhT-9CPSjo0NlGKU2g?e=TkmgfQ) |
 
## Qué hace
 
Con **una sola cámara** (la webcam del portátil), sin Deep Learning (solo OpenCV y NumPy):
 
1. **Se desbloquea con dorsales.** Cuatro jugadoras muestran su número, una a una, a una región de lectura. Si el orden es el correcto (por defecto `7 → 4 → 2 → 4`) se activa el sistema; si no, error y reinicio.
2. **Sigue el balón** con una *bounding box*: verde si es una detección real, naranja y fina si es una posición predicha.
3. **Cuenta los toques seguidos**, guarda la mejor racha y dice por qué terminó (`floor`, `caught`, `lost`…).
4. **Mide la rapidez** del balón (px/s y km/h aproximados) con una escala px/m obtenida de la gravedad.
5. **Graba** un vídeo anotado con los **FPS de procesamiento incrustados** y un CSV con cada evento.
 
## Arquitectura
 
```
cámara / vídeo → corrección de distorsión → SEGURIDAD (4 dorsales en orden)
              → TRACKER (caja del balón + rapidez + toques) → HUD → pantalla + vídeo + CSV
```
 
| Módulo | Archivo | Técnica |
|---|---|---|
| Calibración (offline) | `calibrate_camera.py`, `calibration_utils.py` | Tablero de ajedrez, `calibrateCamera`, corrección con `remap` |
| Detección de patrones | `jersey_reader.py` | Otsu, polaridad automática, morfología, componentes conexas, agujeros del dígito, *template matching* |
| Extracción de información | `sequence_decoder.py` | Máquina de estados: confirma, memoriza 4, valida, reinicia |
| Tracker | `ball_tracker.py` | MOG2 + máscara HSV + forma, filtro de Kalman `[x, y, vx, vy]` |
| Rapidez y toques | `speed_estimator.py`, `event_detector.py` | Ajuste por mínimos cuadrados; velocidad real frente a la esperada por la gravedad |
| Salida de vídeo | `video_io.py`, `overlay.py`, `main.py` | HUD con estado, caja, contadores y FPS; `demo.mp4` y `events.csv` |
 
La secuencia completa de transformaciones de la imagen está en la memoria; con la tecla `p` el programa guarda cada etapa en `output/stages/`.
 
## Inicio rápido
 
```powershell
git clone <url-del-repositorio>
cd Rally-Tracker-Computer_Vision_Project
py -3 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt        # Python 3.9–3.13
 
python main.py                         # webcam: dorsales y después contador de toques
```
 
La calibración de nuestra webcam ya está en `calibration/` (`calibration.npz`). Para calibrar la tuya, pon tus fotos del tablero en `calibration/images/` y ejecuta `python calibrate_camera.py` (la carpeta `calibration/images/` no está en el repositorio: créala).
 
### Opciones
 
```powershell
python main.py --skip-security                            # directo al contador (para practicar)
python main.py --sequence 7 4 2 4                         # otra secuencia de dorsales
python main.py --camera 1 --width 1280 --height 720       # elegir cámara y resolución
python main.py --video clips\toques.mp4 --skip-security   # repetir pruebas con un vídeo
```
 
**Teclas:** `q`/ESC salir · `r` reiniciar secuencia · `n` poner a cero los contadores · clic: mover la línea del suelo · `d` ver máscaras · `p` guardar las etapas en `output/stages/` · ESPACIO pausa.
 
**Antes de empezar:** portátil fijo a 2–3 m, buena luz de frente y sin lámparas en el encuadre; haz clic en la ventana a la altura del suelo (o de las rodillas). No se usa modo espejo (invertiría los dorsales).
 
**Salidas:** `output/demo.mp4` y `output/events.csv` (`TOUCH`, `BOUNCE`, `STREAK_END` con instante y motivo).
 
## Resultados
 
| Prueba | Resultado |
|---|---|
| Calibración (22 fotos, 1920×1080) | **RMS 0,484 px**; fx = 1201, fy = 1200; campo de visión 77° × 48° |
| Secuencia correcta `7 → 4 → 2 → 4` | `UNLOCKED`, arranca el contador |
| Secuencia en orden incorrecto | `WRONG SEQUENCE`, contador bloqueado y reinicio |
| Racha de toques de dedos en clase | **20 de 20** toques contados, sin falsos; fin de racha `caught` |
| Rendimiento en clase | ≈ **30 FPS** con la corrección de distorsión activa (límite de la webcam) |
 
## Limitaciones
 
- Los rangos de color del balón dependen de la luz; se ajustan en `config.py`.
- Una sola cámara: la rapidez es la proyectada en el plano de imagen (`~km/h approx`).
- Las plantillas de dígitos usan fuentes de OpenCV, cuyo «0» lleva una barra; el lector funciona con ceros normales.
- Los eventos aparecen con ≈ 0,15 s de retraso (el instante guardado es el del contacto).
- Pensado para una persona dando toques de frente a una cámara fija.
 
## Futuros desarrollos
 
La propuesta inicial era analizar un **partido**: registrar saques, toques por equipo, botes en pista y contactos con la red desde una cámara fija en el pabellón (con homografía de la pista). También: segunda cámara para medir profundidad y velocidad real, aprendizaje del color del balón en línea y grabación a 60 fps.
 
## Estructura del repositorio
 
```
main.py                 programa principal
config.py               todos los parámetros ajustables
calibrate_camera.py     calibración offline (+ calibration_utils.py)
jersey_reader.py        lector de dorsales
sequence_decoder.py     decodificador de la secuencia
ball_tracker.py         detección y seguimiento del balón
speed_estimator.py      rapidez
event_detector.py       toques, botes y rachas
video_io.py · overlay.py   entrada/salida de vídeo y HUD
calibration/            resultados de la calibración (.npz, .json, imágenes)
```
 
## Uso de asistentes de IA
 
Hemos utilizado Claude (Anthropic) como asistente de programación y de resolución de problemas. La idea, el diseño del sistema, la calibración, las grabaciones, las pruebas con cámara real y el ajuste de los parámetros son de las autoras.