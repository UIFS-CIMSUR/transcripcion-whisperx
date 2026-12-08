# Transcripción de audio con identificación de hablantes (WhisperX)

Herramienta sencilla para transcribir audios **en español** e identificar **quién habla en cada momento** (diarización), totalmente en local y usando solo el procesador (no requiere tarjeta gráfica NVIDIA).

Usa [WhisperX](https://github.com/m-bain/whisperx), que combina:

- **faster-whisper** con el modelo `large-v3-turbo` para la transcripción.
- **Alineación por palabra**, para obtener marcas de tiempo precisas.
- **pyannote `speaker-diarization-community-1`**, para separar a los hablantes.

## Qué hace

1. Pide una ruta de origen: un archivo de audio o una carpeta (se buscan audios también en subcarpetas).
2. Pide una carpeta de salida.
3. Pregunta cuántos hablantes hay (opcional; ver [Número de hablantes](#número-de-hablantes)).
4. Transcribe cada audio y guarda los resultados en varios formatos: `.txt`, `.srt`, `.vtt`, `.tsv` y `.json`, con etiquetas `SPEAKER_00`, `SPEAKER_01`, etc.

Formatos admitidos: `.mp3 .wav .m4a .flac .ogg .aac .mp4 .mkv .webm .wma .opus`

## Requisitos

- Windows 10/11 (el script de Python también funciona en Linux/macOS).
- Python **3.10 a 3.13** (probado con 3.13). WhisperX 3.8.6 no funciona con Python 3.14.
- [FFmpeg](https://ffmpeg.org/) disponible en el `PATH` (en Windows: `winget install Gyan.FFmpeg`).
- Alrededor de 16 GB de RAM para `large-v3-turbo` (ver [Solución de problemas](#solución-de-problemas)).
- Una cuenta gratuita de [HuggingFace](https://huggingface.co).

## Instalación

```bat
git clone <url-de-este-repositorio>
cd <carpeta-del-repositorio>

python -m venv .venv
.venv\Scripts\activate

pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### Token de HuggingFace

La diarización usa un modelo de acceso restringido:

1. Acepta las condiciones de uso en <https://huggingface.co/pyannote/speaker-diarization-community-1>.
2. Crea un token de **lectura** en <https://huggingface.co/settings/tokens>.
3. Copia `.env.example` como `.env` y pega tu token:

   ```
   HF_TOKEN=hf_...
   ```

> `.env` está excluido del repositorio en `.gitignore`. **Nunca subas tu token.**

## Uso

Haz doble clic en `transcribir.bat` o ejecuta:

```bat
python transcribir.py
```

La primera ejecución descarga los modelos (unos 1.6 GB para `large-v3-turbo`).

### Número de hablantes

Después de la carpeta de salida, el script pregunta:

```
Cuantos hablantes hay? (numero exacto, rango como 2-4, o Enter si no sabes):
```

| Respuesta | Efecto |
|-----------|--------|
| `2` | Busca exactamente 2 hablantes. |
| `2-4` | Busca entre 2 y 4 hablantes. |
| *(Enter)* | El modelo decide cuántos hay. |

Conviene indicarlo cuando **sabes cuántas personas hablan**, por ejemplo en una entrevista entre dos personas o en un panel con un número fijo de ponentes. Así se evita que una misma voz se parta en dos hablantes, o que dos voces parecidas se junten en una. Si no estás seguro, es mejor dar un rango o dejarlo vacío. La respuesta se aplica a todos los audios de esa ejecución, así que agrupa en una misma carpeta los audios con un número de hablantes similar.

### Archivos de salida

Por cada audio se generan cinco archivos con este nombre:

```
<nombre del audio> WhisperX <modelo>.<ext>
```

Por ejemplo, para `Entrevista 01.mp3` con el modelo por defecto:

```
Entrevista 01 WhisperX large-v3-turbo.txt
Entrevista 01 WhisperX large-v3-turbo.srt
Entrevista 01 WhisperX large-v3-turbo.vtt
Entrevista 01 WhisperX large-v3-turbo.tsv
Entrevista 01 WhisperX large-v3-turbo.json
```

Incluir el modelo en el nombre permite comparar transcripciones del mismo audio hechas con distintos modelos. Si ya existe un archivo con ese nombre, no se sobrescribe: se guarda como `… (2).srt`, `… (3).srt`, etc., y se avisa en la consola.

### Registro de cada ejecución

En la misma carpeta de salida se crea un archivo de control por ejecución:

```
Registro WhisperX 2026-12-08 15-30-12.txt
```

Contiene:

- **Datos generales**: fecha y hora de inicio, modelo, hilos, lote, número de hablantes indicado, versiones, carpeta de origen y lista de audios con su tamaño.
- **Por cada audio**: hora de inicio y fin, duración del audio, tiempo de proceso, resultado (OK o ERROR), número de segmentos, **hablantes identificados con su tiempo de habla** y nombres de los archivos generados.
- **Todos los mensajes, avisos y errores de WhisperX**, marcados con `|` al inicio de la línea.
- **Resumen final**: estado (`COMPLETADO`, `INTERRUMPIDO POR EL USUARIO` o `ERROR INESPERADO`), audios completados, con error y sin procesar, y duración total.

El registro se escribe en disco a medida que avanza el proceso. Si la ventana se cierra por accidente, queda guardado todo lo ocurrido hasta ese momento; si falta el bloque de resumen final, significa que la ejecución no terminó.

Al terminar, la ventana ya no se cierra con cualquier tecla: hay que presionar **Enter**.

> **Consejo para consolidar en Pinpoint:** usa el archivo `.srt`, no solo el `.txt`. El `.srt` conserva las marcas de tiempo y el hablante de cada segmento, lo que permite ubicar cada fragmento en el audio original.

### Idioma

El idioma está fijo en **español**. Los pasajes en otras lenguas (tsotsil, tseltal, tojolabal, etc.) saldrán mal transcritos o traducidos de forma aproximada, y **deben revisarse a mano**.

## Configuración opcional (`.env`)

| Variable          | Por defecto            | Descripción |
|-------------------|------------------------|-------------|
| `HF_TOKEN`        | *(obligatorio)*        | Token de lectura de HuggingFace. |
| `WHISPER_MODEL`   | `large-v3-turbo`       | Modelo de Whisper: `small`, `medium`, `large-v3`, `large-v3-turbo`. |
| `CPU_THREADS`     | núcleos lógicos − 4    | Hilos del procesador para la transcripción. |
| `BATCH_SIZE`      | `4`                    | Fragmentos procesados a la vez. Un valor menor usa menos RAM. |
| `WHISPERX_PYTHON` | *(vacío)*              | Ruta a un `python.exe` concreto, si el entorno no está en `.venv`. Solo lo usa `transcribir.bat`. |

## Rendimiento orientativo

Solo con procesador, una hora de audio puede tardar **entre 1 y 2 horas** con `large-v3-turbo` en un procesador de escritorio moderno. Para ir más rápido a costa de precisión, usa `WHISPER_MODEL=medium` o `small`.

## Solución de problemas

| Mensaje | Causa y solución |
|---------|------------------|
| `RuntimeError: mkl_malloc: failed to allocate memory` | No hay memoria suficiente. Reinicia el equipo, cierra programas pesados o baja `BATCH_SIZE` a `2` o `1`. |
| `torchcodec is not installed correctly…` | Aviso inofensivo: WhisperX carga el audio con FFmpeg por su cuenta. |
| `'hf_xet' package is not installed` | Aviso inofensivo; solo afecta a la velocidad de descarga de modelos. |
| Error 401/403 al descargar pyannote | No aceptaste las condiciones del modelo o el token no es válido. |

## Privacidad

Todo el procesamiento ocurre en tu equipo; los audios no se envían a ningún servicio. Internet solo se usa para descargar los modelos la primera vez. El `.gitignore` excluye audios y transcripciones para evitar subirlos por accidente.

## Autoría

**Dr. Nicolás Vargas Ramírez**<br>
Técnico Académico Asociado C | SNII 1<br>
Coordinador de la Unidad de Información de la Frontera Sur (UIFS)<br>
Centro de Investigaciones Multidisciplinarias sobre Chiapas y la Frontera Sur (CIMSUR)<br>
Universidad Nacional Autónoma de México (UNAM)

- Correo electrónico: nicovargas@unam.mx
- Página web: https://www.cimsur.unam.mx/
- ResearchGate: https://www.researchgate.net/profile/Nicolas-Vargas-Ramirez
- Teléfono: (+52) 967 678 2891 ext. 134
- Dirección: María Adelina Flores # 34-A, Barrio de Guadalupe, C.P. 29230, San Cristóbal de Las Casas, Chiapas, México

## Licencia

Ver [LICENSE](LICENSE). WhisperX, faster-whisper y pyannote tienen sus propias licencias, y los modelos de pyannote requieren aceptar sus condiciones de uso en HuggingFace.
