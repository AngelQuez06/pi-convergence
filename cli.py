"""Interactive CLI menu for running Pi convergence experiments without flooding stdout."""

import time

import matplotlib.pyplot as plt

from kernels import extract_mpf_details, gauss_legendre, xorshift_montecarlo

DEFAULT_SEED = 24035241432
DEFAULT_MC_POINTS = 500_000
DEFAULT_GL_ITERATIONS = 18
DEFAULT_GL_DIGITS = 100_000


def _prompt_int(label: str, default: int, minimum: int = 1) -> int:
    raw = input(f"{label} [{default}]: ").strip()
    if not raw:
        return default
    try:
        value = int(raw)
        return value if value >= minimum else default
    except ValueError:
        print(f"Entero inválido; se usará el valor por defecto ({default}).")
        return default


def run_montecarlo_cli() -> None:
    """Run Xorshift64 Monte Carlo and optionally display the distribution plot."""
    seed = _prompt_int("Semilla PRNG", DEFAULT_SEED, minimum=1)
    points = _prompt_int("Iteraciones", DEFAULT_MC_POINTS, minimum=1_000)

    t0 = time.perf_counter()
    pi_est, sample_x, sample_y = xorshift_montecarlo(seed, points, sample_step=1)
    elapsed = time.perf_counter() - t0

    print("\n--- Monte Carlo (Xorshift64) ---")
    print(f"Pi aproximado   : {pi_est:.10f}")
    print(f"Tiempo          : {elapsed:.4f} s")

    show_plot = input("¿Mostrar gráfica de dispersión? (s/N): ").strip().lower()
    if show_plot in ("s", "y"):
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.scatter(sample_x, sample_y, color="red", marker="o", s=1)
        ax.set_title("Distribución del Algoritmo Aleatorio (Xorshift64)")
        ax.set_xlabel("Iteración")
        ax.set_ylabel("Valor Normalizado")
        plt.show()
        plt.close(fig)


def ensure_gauss_legendre(cache: dict) -> dict:
    """Return cached Gauss-Legendre details or compute them on demand."""
    if cache.get("details") is not None:
        return cache["details"]

    iterations = _prompt_int("Iteraciones de Gauss-Legendre", DEFAULT_GL_ITERATIONS, minimum=1)
    digits = _prompt_int("Dígitos decimales objetivo", DEFAULT_GL_DIGITS, minimum=10)

    t0 = time.perf_counter()
    pi_val = gauss_legendre(iterations, digits)
    details = extract_mpf_details(pi_val, digits)
    details["elapsed"] = time.perf_counter() - t0
    details["iterations"] = iterations
    details["digits"] = digits
    cache["details"] = details
    return details


def print_gl_summary(details: dict) -> None:
    """Display Gauss-Legendre precision, memory footprint, and error metrics."""
    print("\n--- Resumen Gauss-Legendre ---")
    print(f"Iteraciones       : {details['iterations']}")
    print(f"Dígitos           : {details['digits']:,}")
    print(f"Tiempo            : {details['elapsed']:.4f} s")
    print(f"Bits de precisión : {details['precision_bits']:,} bits")
    print(f"Bits en mantisa   : {details['active_bits']:,} bits")
    print(f"Exponente binario : {details['exponent']}")
    print(f"Tamaño en RAM     : {details['memory_bytes']:,} bytes")
    print(f"Error vs mp.pi    : {details['abs_error_str']}")


def handle_large_output(title: str, data: str, default_filename: str) -> None:
    """Preview, print in full, or export large decimal/binary outputs safely."""
    print(f"\n--- {title} ({len(data):,} caracteres) ---")
    print(f"Inicio (120) : {data[:120]}...")
    print(f"Final  (120) : ...{data[-120:]}")
    print("  [p] Imprimir todo en consola")
    print(f"  [s] Guardar en {default_filename}")
    print("  [Enter] Volver al menú")

    choice = input("Elige una acción: ").strip().lower()
    if choice == "p":
        print(data)
    elif choice == "s":
        with open(default_filename, "w", encoding="utf-8") as f:
            f.write(data)
        print(f"Guardado en {default_filename}")


def main() -> None:
    """Run the interactive CLI menu."""
    gl_cache: dict = {}

    while True:
        print("\n=== Convergencia de Pi (CLI) ===")
        print("1. Ejecutar Monte Carlo (Xorshift64)")
        print("2. Ejecutar Gauss-Legendre (resumen y error)")
        print("3. Ver / exportar dígitos decimales")
        print("4. Ver / exportar bits de mantisa binaria")
        print("5. Reiniciar parámetros de Gauss-Legendre")
        print("0. Salir")

        option = input("Elige una opción: ").strip()
        if option == "1":
            run_montecarlo_cli()
        elif option == "2":
            details = ensure_gauss_legendre(gl_cache)
            print_gl_summary(details)
        elif option == "3":
            details = ensure_gauss_legendre(gl_cache)
            handle_large_output("Dígitos Decimales", details["decimal_str"], "pi_decimals.txt")
        elif option == "4":
            details = ensure_gauss_legendre(gl_cache)
            handle_large_output("Mantisa Binaria", details["binary_str"], "pi_binary.txt")
        elif option == "5":
            gl_cache.clear()
            print("Caché de Gauss-Legendre reiniciada.")
        elif option == "0":
            break
        else:
            print("Opción inválida.")


if __name__ == "__main__":
    main()
