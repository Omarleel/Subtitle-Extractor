# Subtitle Extractor

Aplicación local para convertir subtítulos renderizados (hardcoded/burned-in) en SRT UTF-8. No transcribe audio, no traduce y no usa un servicio OCR remoto. El modelo se descarga en el primer uso.

## Instalación (Windows 11, PowerShell)

Requisitos: Python 3.12 de 64 bits, Node.js 22 LTS, conexión inicial a internet, espacio para modelos y una copia del video. La versión de Python elegida es deliberadamente conservadora para compatibilidad con ruedas de PaddlePaddle. PyAV incluye bibliotecas FFmpeg en las ruedas habituales; no requiere instalar ffmpeg.exe para este flujo.

Desde la raíz del proyecto, abrir una terminal:

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install paddlepaddle==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import paddle; paddle.utils.run_check()"
.\.venv\Scripts\python.exe -m uvicorn subextract.main:app --host 127.0.0.1 --port 8000
```

En otra terminal, desde la raíz:

```powershell
cd frontend
npm install
npm run dev
```

Abrir http://127.0.0.1:5173. Swagger: http://127.0.0.1:8000/docs. No exponer a internet: no hay autenticación y se procesan archivos locales. El backend debe utilizar un solo proceso (sin `--workers` múltiples).

### GPU opcional (NVIDIA)

Usar un entorno virtual separado. Instalar `paddlepaddle-gpu` en vez de `paddlepaddle` siguiendo la matriz oficial de versión de CUDA, controlador, sistema y Python: https://www.paddlepaddle.org.cn/install/quick . No instalar las variantes CPU y GPU simultáneamente. Verificar `paddle.is_compiled_with_cuda()` y `paddle.utils.run_check()`; seleccionar GPU NVIDIA en la interfaz. Si falla, utilizar CPU. No se configura automáticamente CUDA.

### Linux/macOS

Crear `python3.12 -m venv .venv` y usar `.venv/bin/python` en lugar de `.venv\Scripts\python.exe`; consultar la instalación de PaddlePaddle correspondiente a la plataforma. No se ha validado GPU en macOS.

## Uso

1. Importar video. Se copia a `backend/data/videos` con ID aleatorio. Límite configurable `MAX_VIDEO_BYTES` (20 GiB por defecto, aplicado al copiar la carga recibida). Para cambiar la ruta usar `SUBEXTRACT_DATA`.
2. Desplazarse a un fotograma con subtítulos. Arrastrar un rectángulo que cubra todas las líneas y evite logos/carteles. La selección se hace sobre la imagen decodificada real, sin barras del reproductor. La reproducción nativa del navegador es opcional; para MKV u otros códecs no soportados usar el deslizador de fotogramas del servidor.
3. Elegir modelo: PP-OCRv6 Small (predeterminado), Medium o PP-OCRv5 especializado en inglés. El paquete PaddleOCR es 3.7.0 en los tres casos. CPU predeterminada; GPU opcional.
4. 100 ms para exploración; 50 ms para mayor precisión; 0 ms (cada fotograma) cuando se necesita precisión temporal máxima. Dos confirmaciones evitan falsos positivos aislados. Una confirmación conserva subtítulos muy breves a costa de más ruido. Similitud 1 desactiva las coincidencias aproximadas (excepto texto idéntico con espacios normalizados). Desfase firmado para corrección manual global.
5. Extraer, revisar, editar tiempos y texto, eliminar o añadir entradas, y exportar. El SRT valida orden, intervalos, texto no vacío y ausencia de solapamiento. Los tiempos se muestran con punto y se exportan con coma. Pulsa el número para ver el fotograma de inicio (incluye desfase aplicado).

## Arquitectura y dependencias

```text
backend/subextract/
  domain/               modelos, agrupación temporal y serialización SRT
  application/          caso de uso ExtractSubtitles y puertos Protocol
  adapters/             PyAV, PaddleOCR, ejecución local, FastAPI
  main.py               composición e inyección de dependencias
backend/tests/          pruebas sin pesos OCR ni video real
frontend/src/           React, estilos Tailwind, cliente REST
```

Dependencias de negocio: `adapters -> application -> domain`. El dominio no importa FastAPI, Paddle, OpenCV ni PyAV. El caso de uso depende de contratos `VideoReader`, `TextRecognizer` y `RecognizerFactory`. La composición inyecta implementaciones; se pueden sustituir motores por dobles o nuevos adaptadores sin modificar el algoritmo de agrupación. `LocalJobs` serializa el acceso al modelo y permite cancelar entre inferencias, sin paralelizar instancias GPU. La API es el adaptador de entrada. El almacenamiento de videos y los trabajos son locales: no hay base de datos; los trabajos y cambios de revisión se pierden al reiniciar o cerrar la página. El archivo SRT descargado es persistente.

## Algoritmo temporal

- PyAV decodifica en orden de presentación y convierte `frame.pts * frame.time_base` a milisegundos relativos al inicio del stream de video. No calcula el tiempo como índice/FPS salvo fallback de la duración del último fotograma. Soporta PTS variables (VFR); el audio no interviene.
- El muestreo selecciona el primer fotograma disponible por intervalo, más el último fotograma. El modo exacto evalúa cada fotograma con PTS válido.
- La ROI usa coordenadas normalizadas [0,1] y se recorta sobre el tamaño real. OCR agrupa cajas por línea, ordenando arriba-abajo e izquierda-derecha. Se reutiliza el resultado si los píxeles de la ROI son exactamente iguales; no se descartan cambios por diferencias de imagen aproximadas.
- Las lecturas de baja confianza se tratan como ausencia de texto. Una máquina de estados confirma transiciones; usa el primer fotograma candidato en modo exacto y el punto medio entre muestras en modo muestreado. Los errores de un solo muestreo se pueden ignorar; coincidencias aproximadas solo para cadenas largas y cuando alguna lectura tiene confianza menor a .85. Se conserva la variante de mayor confianza.
- El muestreo no garantiza una tolerancia fija si hay fotogramas ausentes, OCR erróneo o subtítulos entre muestras. El modo exacto evita el error de muestreo, pero no corrige por sí solo errores OCR. La aparición/desaparición en fundidos depende del umbral de legibilidad. No se realiza una segunda pasada automática de refinamiento.
- Desfase: se aplica al final, recortando tiempos negativos; los positivos pueden superar la duración original. Sin redondeo a segundos. SRT usa intervalos sin solapamientos.

## API

| Método | Ruta | Finalidad |
|---|---|---|
| POST | /api/videos | multipart file, importar y obtener metadatos |
| GET | /api/videos/{id}/frame?t=0 | JPEG y cabecera X-Frame-Time |
| DELETE | /api/videos/{id} | eliminar copia si no está en uso |
| POST | /api/jobs | iniciar extracción con ROI y parámetros |
| GET | /api/jobs/{id} | estado, progreso y resultados al terminar |
| POST | /api/jobs/{id}/cancel | solicitar cancelación |
| POST | /api/export | validar y generar SRT de las entradas editadas |

## Pruebas

```powershell
cd backend
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
cd ..\frontend
npm run build
```

Prueba manual con video propio: seleccionar ROI; analizar un fragmento corto con subtítulos conocidos; comparar SRT con fotogramas de cambio; repetir en modo cada fotograma y comprobar texto, líneas y tiempos. La prueba con motor real requiere los pesos y PaddlePaddle instalados. En el entorno donde se generó este proyecto no estaba instalado PaddleOCR ni PyAV; las pruebas unitarias no sustituyen una prueba real de OCR. Los paquetes npm requieren acceso a su registro.

## Limitaciones de esta primera versión

ROI única fija; no sigue subtítulos que cambian de posición. No hay traducción, corrección lingüística automática, reconocimiento de audio, proyecto persistente, soporte multiusuario ni OCR en streaming. Los trabajos se ejecutan uno a uno y el modo cada fotograma puede ser lento en CPU. Los videos con metadatos de rotación, píxeles no cuadrados o PTS anómalos requieren validación manual; la ROI corresponde a la imagen decodificada, no al video rotado por el reproductor. El texto de otras zonas dentro de la ROI puede ser reconocido como subtítulo. Las copias se eliminan al importar otro video si no hay trabajo activo; limpiar `backend/data/videos` manualmente con el servidor detenido para liberar archivos restantes. No usar con archivos no confiables en un entorno expuesto.

## Referencias oficiales

- https://pypi.org/project/paddleocr/3.7.0/
- https://www.paddleocr.ai/main/en/version3.x/pipeline_usage/OCR.html
- https://www.paddleocr.ai/latest/en/quick_start.html
- https://pyav.basswood-io.com/docs/stable/
