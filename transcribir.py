import os
import sys
import json
import platform
import subprocess
import traceback
from datetime import datetime
from importlib import metadata
from pathlib import Path

AUDIO_EXTENSIONS = {'.mp3', '.wav', '.m4a', '.flac', '.ogg', '.aac', '.mp4', '.mkv', '.webm', '.wma', '.opus'}
OUTPUT_EXTENSIONS = ('.txt', '.srt', '.vtt', '.tsv', '.json')  # formatos que genera WhisperX

# Valores por defecto (se pueden sobrescribir en .env con WHISPER_MODEL y CPU_THREADS)
DEFAULT_MODEL = 'large-v3-turbo'   # mucho mas preciso que 'small' y aun viable en CPU
DEFAULT_THREADS = max(1, (os.cpu_count() or 8) - 4)  # deja algunos hilos libres para el sistema
DIARIZE_MODEL = 'pyannote/speaker-diarization-community-1'
DEFAULT_BATCH_SIZE = 4  # menor = menos memoria RAM (WhisperX usa 8 por defecto)

SEPARADOR = "============================================"
LINEA = "--------------------------------------------"


class RunLog:
    """Escribe en consola y en un archivo de registro, guardando en disco al instante
    para que nada se pierda si la ventana se cierra."""

    def __init__(self, path: Path):
        self.path = path
        self.file = open(path, 'a', encoding='utf-8')

    def write(self, text: str) -> None:
        self.file.write(text)
        self.file.flush()
        os.fsync(self.file.fileno())

    def msg(self, text: str = '') -> None:
        print(text, flush=True)
        self.write(text + '\n')

    def close(self) -> None:
        self.file.close()


def now() -> datetime:
    return datetime.now()


def fmt_dt(dt: datetime) -> str:
    return dt.strftime('%Y-%m-%d %H:%M:%S')


def fmt_dur(seconds: float | None) -> str:
    if seconds is None:
        return 'desconocida'
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def fmt_size(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def load_env(env_path: Path) -> dict:
    env_vars = {}
    if not env_path.exists():
        return env_vars
    with open(env_path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                key, _, value = line.partition('=')
                env_vars[key.strip()] = value.strip().strip('"').strip("'")
    return env_vars


def get_audio_files(path_str: str) -> list[Path]:
    path = Path(path_str)
    if not path.exists():
        return []
    if path.is_file():
        return [path] if path.suffix.lower() in AUDIO_EXTENSIONS else []
    return sorted(f for f in path.rglob('*') if f.is_file() and f.suffix.lower() in AUDIO_EXTENSIONS)


def ask_path(prompt: str, must_exist: bool = False) -> Path:
    while True:
        raw = input(prompt).strip().strip('"').strip("'")
        if not raw:
            print("  La ruta no puede estar vacia. Intenta de nuevo.")
            continue
        path = Path(raw)
        if must_exist and not path.exists():
            print(f"  No se encontro: {path}. Intenta de nuevo.")
            continue
        return path


def parse_speakers(raw: str) -> tuple[int, int]:
    """Convierte '2' en (2, 2) y '2-4' en (2, 4). Lanza ValueError si no es valido."""
    parts = [p.strip() for p in raw.split('-')]
    if len(parts) == 1:
        parts = parts * 2
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        raise ValueError
    min_s, max_s = int(parts[0]), int(parts[1])
    if min_s < 1 or min_s > max_s:
        raise ValueError
    return min_s, max_s


def ask_speakers() -> tuple[int, int] | None:
    while True:
        raw = input("Cuantos hablantes hay? (numero exacto, rango como 2-4, o Enter si no sabes): ").strip()
        if not raw:
            return None
        try:
            return parse_speakers(raw)
        except ValueError:
            print("  Entrada no valida. Escribe un numero (ej. 2), un rango (ej. 2-4) o deja vacio.")


def describe_speakers(speakers: tuple[int, int] | None) -> str:
    if speakers is None:
        return 'auto'
    min_s, max_s = speakers
    return str(min_s) if min_s == max_s else f"{min_s}-{max_s}"


def unique_path(path: Path) -> Path:
    """Devuelve path si no existe; si existe, agrega ' (2)', ' (3)', etc."""
    if not path.exists():
        return path
    n = 2
    while True:
        candidate = path.with_name(f"{path.stem} ({n}){path.suffix}")
        if not candidate.exists():
            return candidate
        n += 1


def rename_outputs(audio_file: Path, output_dir: Path, model: str, log: RunLog) -> dict[str, Path]:
    """Renombra '<audio>.<ext>' a '<audio> WhisperX <modelo>.<ext>' sin sobrescribir nada.
    Devuelve {extension: ruta_final} de los archivos que quedaron."""
    model_label = model.replace('/', '-').replace('\\', '-')
    finales = {}
    for ext in OUTPUT_EXTENSIONS:
        src = output_dir / f"{audio_file.stem}{ext}"
        if not src.exists():
            log.msg(f"  [!] No se encontro {src.name}; se omite.")
            continue
        wanted = output_dir / f"{audio_file.stem} WhisperX {model_label}{ext}"
        dst = unique_path(wanted)
        if dst != wanted:
            log.msg(f"  [!] Ya existia {wanted.name}; se guarda como {dst.name}")
        try:
            src.rename(dst)
            finales[ext] = dst
        except OSError as e:
            log.msg(f"  [!] No se pudo renombrar {src.name}: {e}")
            finales[ext] = src
    return finales


def audio_duration(path: Path) -> float | None:
    """Duracion del audio en segundos usando ffprobe; None si no se puede obtener."""
    try:
        r = subprocess.run(
            ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
             '-of', 'default=noprint_wrappers=1:nokey=1', str(path)],
            capture_output=True, text=True, timeout=60,
        )
        return float(r.stdout.strip())
    except Exception:
        return None


def speaker_summary(json_path: Path) -> tuple[int, dict[str, float]]:
    """Lee el .json de WhisperX y devuelve (numero de segmentos, {hablante: segundos hablados})."""
    with open(json_path, encoding='utf-8') as f:
        data = json.load(f)
    segments = data.get('segments', [])
    totals: dict[str, float] = {}
    for seg in segments:
        spk = seg.get('speaker') or 'SIN_ASIGNAR'
        dur = max(0.0, float(seg.get('end', 0)) - float(seg.get('start', 0)))
        totals[spk] = totals.get(spk, 0.0) + dur
    return len(segments), dict(sorted(totals.items()))


def clean_log_line(raw: bytes) -> str:
    """Quita los redibujados de barras de progreso (\\r) y deja solo el estado final de la linea."""
    text = raw.decode('utf-8', errors='replace').rstrip('\r')
    return text.split('\r')[-1]


def build_command(audio_file: Path, output_dir: Path, hf_token: str, model: str, threads: int,
                  batch_size: int, speakers: tuple[int, int] | None) -> list[str]:
    cmd = [
        sys.executable, '-m', 'whisperx',
        str(audio_file),
        '--language', 'es',
        '--diarize',
        '--diarize_model', DIARIZE_MODEL,
        '--hf_token', hf_token,
        '--device', 'cpu',
        '--compute_type', 'int8',
        '--model', model,
        '--threads', str(threads),
        '--batch_size', str(batch_size),
        '--output_dir', str(output_dir),
    ]
    if speakers is not None:
        cmd += ['--min_speakers', str(speakers[0]), '--max_speakers', str(speakers[1])]
    return cmd


def run_whisperx(cmd: list[str], log: RunLog) -> int:
    """Ejecuta WhisperX mostrando su salida en consola y copiandola al registro linea por linea.
    Devuelve el codigo de salida."""
    env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8')
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    console = sys.stdout.buffer
    pending = b''
    try:
        while True:
            chunk = proc.stdout.read1(4096)
            if not chunk:
                break
            console.write(chunk)
            console.flush()
            pending += chunk
            *lines, pending = pending.split(b'\n')
            for line in lines:
                text = clean_log_line(line)
                if text.strip():
                    log.write(f"    | {text}\n")
        if pending.strip():
            log.write(f"    | {clean_log_line(pending)}\n")
    finally:
        proc.wait()
    return proc.returncode


def process_audio(audio_file: Path, output_dir: Path, hf_token: str, model: str, threads: int,
                  batch_size: int, speakers: tuple[int, int] | None, log: RunLog) -> bool:
    duracion = audio_duration(audio_file)
    inicio = now()
    log.msg(f"  Inicio:          {fmt_dt(inicio)}")
    log.msg(f"  Duracion audio:  {fmt_dur(duracion)}")
    log.write("  Salida de WhisperX:\n")

    cmd = build_command(audio_file, output_dir, hf_token, model, threads, batch_size, speakers)
    code = run_whisperx(cmd, log)

    fin = now()
    proceso = (fin - inicio).total_seconds()
    log.msg(f"  Fin:             {fmt_dt(fin)}")
    log.msg(f"  Tiempo proceso:  {fmt_dur(proceso)}" +
            (f"  ({proceso / duracion:.2f} x duracion del audio)" if duracion else ''))

    if code != 0:
        log.msg(f"  Resultado:       ERROR (codigo de salida {code}). Revisa las lineas de WhisperX arriba.")
        return False

    finales = rename_outputs(audio_file, output_dir, model, log)
    log.msg("  Resultado:       OK")

    json_path = finales.get('.json')
    if json_path:
        try:
            n_seg, totals = speaker_summary(json_path)
            habla_total = sum(totals.values()) or 1
            log.msg(f"  Segmentos:       {n_seg}")
            log.msg(f"  Hablantes identificados: {len(totals)}")
            for spk, secs in totals.items():
                log.msg(f"    - {spk}: {fmt_dur(secs)} ({secs / habla_total:.0%} del habla)")
        except Exception as e:
            log.msg(f"  [!] No se pudo leer el resumen de hablantes: {e}")

    if finales:
        log.msg("  Archivos generados:")
        for path in finales.values():
            log.msg(f"    - {path.name}")
    return True


def main():
    script_dir = Path(__file__).parent
    env_vars = load_env(script_dir / '.env')
    hf_token = env_vars.get('HF_TOKEN', '').strip()
    model = env_vars.get('WHISPER_MODEL', '').strip() or DEFAULT_MODEL
    try:
        threads = int(env_vars.get('CPU_THREADS', '') or DEFAULT_THREADS)
    except ValueError:
        threads = DEFAULT_THREADS
    try:
        batch_size = int(env_vars.get('BATCH_SIZE', '') or DEFAULT_BATCH_SIZE)
    except ValueError:
        batch_size = DEFAULT_BATCH_SIZE

    print(f"\n{SEPARADOR}\n   WhisperX - Transcripcion de Audio")
    print(f"   Modelo: {model} | Idioma: es | CPU/int8 | Hilos: {threads} | Lote: {batch_size}")
    print(f"{SEPARADOR}\n")

    if not hf_token:
        print("[!] No se encontro HF_TOKEN en el archivo .env")
        print(f"    Crea '{script_dir / '.env'}' con: HF_TOKEN=tu_token_aqui")
        print()
        hf_token = input("    O ingresa tu token de HuggingFace ahora: ").strip()
        if not hf_token:
            print("\nToken requerido para la diarizacion. Saliendo.")
            sys.exit(1)

    print()
    input_path = ask_path("Ruta de origen (archivo o carpeta con audios): ", must_exist=True)

    audio_files = get_audio_files(str(input_path))
    if not audio_files:
        print(f"\nNo se encontraron archivos de audio en: {input_path}")
        print(f"Formatos soportados: {', '.join(sorted(AUDIO_EXTENSIONS))}")
        sys.exit(1)

    print(f"\nArchivos encontrados ({len(audio_files)}):")
    for f in audio_files:
        print(f"  - {f.name}")

    print()
    output_path = ask_path("Ruta de salida para las transcripciones: ")
    output_path.mkdir(parents=True, exist_ok=True)

    print()
    speakers = ask_speakers()

    inicio_total = now()
    log = RunLog(output_path / f"Registro WhisperX {inicio_total:%Y-%m-%d %H-%M-%S}.txt")

    try:
        version = metadata.version('whisperx')
    except metadata.PackageNotFoundError:
        version = 'desconocida'

    log.write(f"{SEPARADOR}\n  REGISTRO DE TRANSCRIPCION - WhisperX\n{SEPARADOR}\n")
    log.msg(f"\n{LINEA}")
    log.msg(f"  Inicio general:  {fmt_dt(inicio_total)}")
    log.msg(f"  Modelo: {model} | Hilos: {threads} | Lote: {batch_size} | Hablantes: {describe_speakers(speakers)}")
    log.write(f"  Idioma: es | Dispositivo: cpu/int8 | Diarizacion: {DIARIZE_MODEL}\n")
    log.write(f"  WhisperX {version} | Python {platform.python_version()} | {platform.platform()}\n")
    log.write(f"  Origen: {input_path}\n")
    log.msg(f"  Guardando resultados en: {output_path}")
    log.msg(f"  Registro: {log.path.name}")
    log.write(f"  Audios a procesar ({len(audio_files)}):\n")
    for f in audio_files:
        log.write(f"    - {f.name} ({fmt_size(f.stat().st_size)})\n")
    log.msg(LINEA)

    exitosos = []
    fallidos = []
    estado_final = 'COMPLETADO'

    try:
        for i, audio_file in enumerate(audio_files, 1):
            log.msg(f"\n[{i}/{len(audio_files)}] Procesando: {audio_file.name}")
            ok = process_audio(audio_file, output_path, hf_token, model, threads, batch_size, speakers, log)
            (exitosos if ok else fallidos).append(audio_file.name)
    except KeyboardInterrupt:
        estado_final = 'INTERRUMPIDO POR EL USUARIO'
        log.msg("\n[!] Proceso interrumpido por el usuario (Ctrl+C).")
    except Exception:
        estado_final = 'ERROR INESPERADO'
        log.msg("\n[!] Error inesperado del script:")
        log.msg(traceback.format_exc())

    fin_total = now()
    pendientes = len(audio_files) - len(exitosos) - len(fallidos)
    log.msg(f"\n{SEPARADOR}")
    log.msg(f"  Estado:      {estado_final}")
    log.msg(f"  Completados: {len(exitosos)}/{len(audio_files)}")
    if fallidos:
        log.msg(f"  Con error:   {len(fallidos)}")
        for name in fallidos:
            log.msg(f"    - {name}")
    if pendientes:
        log.msg(f"  Sin procesar: {pendientes}")
    log.msg(f"  Inicio:      {fmt_dt(inicio_total)}")
    log.msg(f"  Fin:         {fmt_dt(fin_total)}")
    log.msg(f"  Duracion:    {fmt_dur((fin_total - inicio_total).total_seconds())}")
    log.msg(f"  Salida:      {output_path}")
    log.msg(f"  Registro:    {log.path.name}")
    log.msg(f"{SEPARADOR}\n")
    log.close()


if __name__ == '__main__':
    main()
