# Transcripción de audio con identificación de hablantes (WhisperX)

Herramienta sencilla para transcribir audios **en español** e identificar **quién habla en cada momento** (diarización), totalmente en local y usando solo el procesador (no requiere tarjeta gráfica NVIDIA).

Usa [WhisperX](https://github.com/m-bain/whisperx), que combina:

- **faster-whisper** con el modelo `large-v3-turbo` para la transcripción.
- **Alineación por palabra**, para obtener marcas de tiempo precisas.
- **pyannote `speaker-diarization-community-1`**, para separar a los hablantes.

## Qué hace

1. Pide una ruta de origen: un archivo de audio o una carpeta (se buscan audios también en subcarpetas).
2. Pide una carpeta de salida.
3. Transcribe cada audio y guarda los resultados en varios formatos: `.txt`, `.srt`, `.vtt`, `.tsv` y `.json`, con etiquetas `SPEAKER_00`, `SPEAKER_01`, etc.

Formatos admitidos: `.mp3 .wav .m4a .flac .ogg .aac .mp4 .mkv .webm .wma .opus`

## Requisitos

- Windows 10/11 (el script de Python también funciona en Linux/macOS).
- Python 3.10 o superior (probado con 3.13).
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

## Licencia

Ver [LICENSE](LICENSE). WhisperX, faster-whisper y pyannote tienen sus propias licencias, y los modelos de pyannote requieren aceptar sus condiciones de uso en HuggingFace.
