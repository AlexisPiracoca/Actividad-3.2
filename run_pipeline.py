import subprocess
import sys
import time
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


def run_step(step_number: int, step_name: str, command: list[str]) -> None:
    print("\n" + "=" * 70)
    print(f"ETAPA {step_number}: {step_name}")
    print("=" * 70)

    start_time = time.time()
    result = subprocess.run(command, cwd=BASE_DIR, check=False)
    elapsed_time = time.time() - start_time

    if result.returncode != 0:
        print("\n" + "!" * 70)
        print(f"ERROR EN LA ETAPA: {step_name}")
        print("El pipeline fue detenido para evitar continuar con datos no válidos.")
        print("!" * 70)
        sys.exit(result.returncode)

    print(f"Etapa completada correctamente en {elapsed_time:.2f} segundos.")


def main() -> None:
    python_exe = sys.executable

    print("\n" + "=" * 70)
    print("PIPELINE MLOPS - ESTANDARIZACIÓN Y CONTROL DE CALIDAD")
    print("Jhon Alexis Piracoca Arcos")
    print("=" * 70)

    run_step(1, "Preparación de datos", [python_exe, "src/prepare.py"])
    run_step(2, "Validación y control de calidad", [python_exe, "src/validate_data.py"])
    run_step(3, "Entrenamiento y registro con MLflow", [python_exe, "src/train.py"])
    run_step(4, "Pruebas automatizadas", [python_exe, "-m", "pytest", "tests/", "-v"])

    print("\n" + "=" * 70)
    print("PIPELINE FINALIZADO CORRECTAMENTE")
    print("=" * 70)
    print("Los datos fueron preparados y validados.")
    print("El modelo fue entrenado y almacenado.")
    print("Las pruebas automatizadas fueron superadas.")
    print("=" * 70)


if __name__ == "__main__":
    main()
