# Profiler por trabajo

Instrumentación granular del procesamiento para localizar cuellos de botella sin
cambiar el muestreo, píxeles, pesos, umbrales, caché OCR ni agrupación temporal.
Está desactivada por defecto y no necesita dependencias nuevas. No optimiza el
algoritmo ni modifica la precisión del reconocimiento.

## Activación

Para medir trabajos iniciados desde la interfaz actual, arrancar el backend desde
la raíz del proyecto en PowerShell:

```powershell
$env:SUBEXTRACT_PROFILE = '1'
.\start-backend.ps1
```

Reiniciar el backend después de cambiar esta variable. Para volver al valor por
defecto, eliminar la variable o asignar `'0'` y reiniciar.

También se puede activar solo para un trabajo en `POST /api/jobs`, añadiendo
`"profile": true` al cuerpo habitual:

```json
{
  "video_id": "ID_DEL_VIDEO_IMPORTADO",
  "region": {"x": 0.1, "y": 0.7, "w": 0.8, "h": 0.25},
  "interval_ms": 100,
  "model": "small",
  "device": "cpu",
  "profile": true
}
```

`false` desactiva el profiler para ese trabajo aunque la variable de entorno esté
activada. Omitir el campo o enviar `null` utiliza el valor del servidor.

## Consulta y archivos

`GET /api/jobs/{id}/profile` devuelve un JSON independiente del resultado OCR,
incluyendo durante la ejecución. Devuelve 404 para un trabajo inexistente y 409
si no se activó el profiler. Las respuestas no se almacenan en caché HTTP.

Al terminar, fallar o cancelar, se guarda `<id>.json` en `data/profiles`, junto al
directorio de videos. Si se configura `SUBEXTRACT_DATA`, el valor predeterminado
es la carpeta `profiles` dentro de su directorio padre. Se puede cambiar con
`SUBEXTRACT_PROFILE_DIR`. La escritura utiliza un temporal en el mismo directorio,
flush, fsync y reemplazo atómico: un lector no ve un JSON parcialmente escrito.
Los archivos sobreviven al reinicio, pero la API consulta solo trabajos en memoria.
No se eliminan automáticamente; se pueden archivar o borrar sin afectar los videos.

Un error al guardar el archivo se registra en el log y en `profile_error` del
estado del trabajo; conserva los subtítulos y permite consultar el informe en
memoria. El endpoint normal de estado incluye `profiling` y `profile_error`, sin
añadirle el informe completo a cada consulta de progreso.

Ejemplo de lectura (ajustar puerto e ID; el script de arranque usa 8001):

```powershell
$base = 'http://127.0.0.1:8001'
$jobId = 'ID_DEL_TRABAJO'
$report = Invoke-RestMethod "$base/api/jobs/$jobId/profile"
$report.stages | Select-Object -First 15 name,calls,self_ms,total_ms,mean_ms,p95_upper_ms,self_pct | Format-Table -AutoSize
$report.counters
```

## Cómo interpretar el informe

- `elapsed_ms`: tiempo de pared del worker, incluyendo la serialización de cues;
  excluye la espera en cola y la persistencia del propio informe.
- `queue_ms`: espera antes de empezar el worker, separada del procesamiento.
- `stages`: ordenadas por `self_ms` descendente. `total_ms` incluye subetapas;
  `self_ms` las resta. **No sumar los tiempos inclusivos** de padres e hijos.
  `self_pct` usa `elapsed_ms` como denominador. El tiempo propio de un padre puede
  incluir lógica sin instrumentar y el coste del profiler.
- Cada etapa incluye llamadas, errores, mínimo, máximo y media exactos sobre las
  duraciones medidas. `p95_upper_ms` es una **cota superior aproximada** del p95,
  calculada con 64 intervalos logarítmicos de nanosegundos, con ancho de factor 2.
  No es un percentil exacto ni una estimación basada en guardar todos los frames.
- Un snapshot en ejecución contiene únicamente spans cerrados. Los padres que
  siguen abiertos aparecen al cerrarse. Los contadores y duraciones son parciales;
  el informe terminal es el adecuado para comparar trabajos completos.
- `frames_per_second` usa los frames procesados por OCR, no todos los decodificados,
  y divide por el tiempo total del worker. Incluye la carga inicial del modelo.
- `metadata` conserva opciones, metadatos del video y versiones del entorno.
  No almacena imágenes, texto reconocido, rutas de entrada ni mensajes de excepción.
  `error_type` identifica la clase del fallo; una cancelación tiene su propio estado.

Las rutas de etapas expresan su jerarquía. Por ejemplo,
`job.extract.ocr.predict_next` pertenece a `job.extract.ocr`:

| Etapa o sufijo | Qué mide |
|---|---|
| `video_info` | Apertura y lectura de metadatos |
| `model_acquire` | Obtención o reutilización del modelo |
| `import_runtime`, `initialize_pipeline` | Importación e inicialización del OCR, incluida una descarga si ocurre |
| `video_next` | Obtención de una muestra del generador de video |
| `open`, `decode_next`, `to_bgr`, `crop`, `close` | Apertura, decodificación, conversión de color, copia ROI y cierre |
| `ocr.cache_key` | Copia inmutable de píxeles para comparación exacta de caché |
| `ocr.preprocess` | Reescalado y borde, con los parámetros originales |
| `ocr.predict_setup`, `ocr.predict_next` | Invocación del pipeline y consumo de sus resultados diferidos |
| `ocr.parse_result`, `ocr.assemble_reading` | Normalización, cajas, orden de líneas y confianza |
| `confidence_filter`, `timeline_feed`, `timeline_finish`, `apply_offset` | Filtrado y construcción temporal |
| `progress`, `video_cleanup`, `serialize_cues` | Notificaciones, liberación y conversión del resultado |

La inferencia puede ejecutarse al llamar a `predict` o al avanzar el iterador:
sumar `predict_setup` y `predict_next` para su coste de host. Los tiempos de
iteradores incluyen la llamada final que detecta agotamiento; esta no cuenta como
error ni como frame/inferencia adicional. Nunca se mantiene un span abierto al
ceder un frame: el tiempo de OCR no se atribuye a la decodificación.

Los contadores `model.cache_hits/misses`, `ocr.cache_hits/misses` y
`ocr.inferences` separan reutilización e inferencia real. `frames.decoded`,
`frames.selected`, `frames.processed`, `frames.skipped_interval`,
`frames.invalid_pts`, `frames.non_monotonic_pts`, `readings.below_threshold` y
`cues.output` ayudan a explicar diferencias entre ejecuciones. Un contador ausente
equivale a cero. `frames.selected` puede superar a `frames.processed` si se cancela
o falla el trabajo después de obtener un frame. El último frame se incluye por la
regla original del lector aunque previamente se haya saltado por intervalo.

## Comparaciones fiables y límites

Usar el mismo video, ROI, opciones, dispositivo y versiones. Separar el primer
trabajo, que puede cargar/descargar modelos, de varias ejecuciones con el modelo
ya cargado. Revisar los aciertos de caché en cada informe y comparar las etapas
propias más costosas. Conservar un SRT de referencia y verificar texto, tiempos y
confianza después de cualquier optimización posterior.

El reloj es `perf_counter_ns`: monotónico, de alta resolución y sin redondear los
acumulados a milisegundos enteros. Se mide **tiempo de pared del host**, incluyendo
esperas. No es tiempo de CPU ni una traza de kernels GPU. No se fuerza sincronización
CUDA ni se modifica el pipeline para separar internamente detección y reconocimiento;
para eso haría falta una sesión específica del profiler del motor.

El collector tiene un escritor (el worker secuencial) y snapshots protegidos por
lock para lectores concurrentes. La activación usa `ContextVar`; los adaptadores
y modelos reutilizados consultan el contexto actual. Si se introducen nuevos hilos
en el procesamiento en el futuro, habrá que definir explícitamente su propagación
y agregación; no compartir el collector como escritor entre varios hilos.

En GPU, la preparación anticipada de video usa un productor con su propio
collector. Al cerrarse el flujo, su informe se incorpora en
`metadata.video_prefetch`, y sus contadores de video se agregan al informe padre.
Durante la ejecución esos contadores pueden estar pendientes de incorporación.
`video_next` en el consumidor mide principalmente espera de la cola; las etapas
de decodificación, conversión y recorte están en el informe del productor.
`queue_put` mide espera para entregar frames cuando la cola está llena. Sus tiempos
se solapan con el OCR: no deben sumarse al tiempo de pared del trabajo ni a sus
tiempos propios. La cola admite dos frames y el productor puede retener uno más
mientras espera. Una cancelación detiene y une el hilo, que cierra su propio lector.
`SUBEXTRACT_GPU_PREFETCH=0` antes de iniciar el servidor desactiva esta preparación
anticipada para comparar o diagnosticar. El modo CPU conserva el flujo secuencial.

La memoria por trabajo depende del número fijo de etapas, no de la duración del
video; no se escriben logs por frame. Activarlo añade relojes, acumulación y locks,
especialmente visibles en etapas muy cortas. Desactivado utiliza operaciones vacías,
sin leer relojes ni acumular datos. Las pruebas verifican igualdad de cues, SRT,
progreso, tiempos y píxeles de video con el profiler activado y desactivado; también
incluyen aislamiento, generadores diferidos, caché, cancelación y fallos de escritura.
