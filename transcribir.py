import os
import sys
import subprocess
from pathlib import Path

AUDIO_EXTENSIONS = {'.mp3', '.wav', '.m4a', '.flac', '.ogg', '.aac', '.mp4', '.mkv', '.webm', '.wma', '.opus'}

# Valores por defecto (se pueden sobrescribir en .env con WHISPER_MODEL y CPU_THREADS)
DEFAULT_MODEL = 'large-v3-turbo'   # mucho mas preciso que 'small' y aun viable en CPU
DEFAULT_THREADS = max(1, (os.cpu_count() or 8) - 4)  # deja algunos hilos libres para el sistema
DIARIZE_MODEL = 'pyannote/speaker-diarization-community-1'
DEFAULT_BATCH_SIZE = 4  # menor = menos memoria RAM (WhisperX usa 8 por defecto)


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


def run_whisperx(audio_file: Path, output_dir: Path, hf_token: str, model: str, threads: int, batch_size: int) -> bool:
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
    result = subprocess.run(cmd)
    return result.returncode == 0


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

    print("""
============================================
   WhisperX - Transcripcion de Audio""")
    print(f"   Modelo: {model} | Idioma: es | CPU/int8 | Hilos: {threads} | Lote: {batch_size}")
    print("============================================\n")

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

    print(f"\nGuardando resultados en: {output_path}")
    print("--------------------------------------------")

    exitosos = []
    fallidos = []

    for i, audio_file in enumerate(audio_files, 1):
        print(f"\n[{i}/{len(audio_files)}] Procesando: {audio_file.name}")
        ok = run_whisperx(audio_file, output_path, hf_token, model, threads, batch_size)
        if ok:
            exitosos.append(audio_file.name)
            print(f"  OK: {audio_file.name}")
        else:
            fallidos.append(audio_file.name)
            print(f"  ERROR: {audio_file.name}")

    print("\n============================================")
    print(f"  Completados: {len(exitosos)}/{len(audio_files)}")
    if fallidos:
        print(f"  Con error:  {len(fallidos)}")
        for name in fallidos:
            print(f"    - {name}")
    print(f"  Salida: {output_path}")
    print("============================================\n")


if __name__ == '__main__':
    main()
