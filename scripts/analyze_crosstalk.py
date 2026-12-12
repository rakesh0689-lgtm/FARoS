import json
from pathlib import Path


RESULT_FILE = Path("results/benchmark_results.json")


def main():
    with RESULT_FILE.open(encoding="utf-8") as f:
        results = json.load(f)

    result = next(
        item
        for item in results
        if item["benchmark"] == "crosstalk_contention"
    )

    sweep = result["crosstalk_results"]["weight_sweep"]

    print()
    print("=" * 72)
    print("CROSSTALK WEIGHT SENSITIVITY")
    print("=" * 72)
    print(
        f"{'Weight':>10} {'Layers':>8} "
        f"{'Duration(ns)':>15} {'Crosstalk':>12} "
        f"{'Cost':>12}"
    )
    print("-" * 72)

    for weight, data in sweep.items():
        print(
            f"{float(weight):10.0f} "
            f"{data['num_layers']:8d} "
            f"{data['total_duration'] * 1e9:15.1f} "
            f"{data['total_crosstalk']:12.4f} "
            f"{data['weighted_cost']:12.1f}"
        )

    print("=" * 72)

    print()
    print("Crossover interpretation:")
    print("Parallel cost = 300 + 0.02 * weight")
    print("Serial cost   = 600")
    print("Crossover     = 15000")
    print()


if __name__ == "__main__":
    main()
