"""Measure convergence and repeatability from the repository root."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import subprocess
import sys

import numpy as np


METRICS = (
    "status", "nfev", "attempts", "initial_size_at_floor", "size_lower_gap_m",
    "cost", "optimality", "point_rmse_m",
)
FITS_PER_RUN = 603
BOUND_TOLERANCE_M = 1e-5


def capture(output: Path, probe: bool) -> None:
    sys.path.insert(0, str(Path.cwd() / "src/simulations/perception/point_cloud_rectangle_fitting"))
    import point_cloud_robustLS_rectangle_fitting as simulation
    import robust_least_squares_detector as implementation

    detector = implementation.OptimizedLShapeDetector
    fit_rectangle = detector._calculate_rectangle
    solve = implementation.least_squares
    fits, corners, metrics, clusters = [], [], [], []
    attempts = []
    digest = sha256()

    def record_solver(residuals, initial_guess, *args, **kwargs):
        result = solve(residuals, initial_guess, *args, **kwargs)
        attempts.append((initial_guess, kwargs["bounds"][0], result))
        return result

    def measured_fit(instance, points):
        attempts.clear()
        rectangle = fit_rectangle(instance, points)
        assert attempts, "detector returned without calling least_squares"
        initial_guess, lower, _ = attempts[0]
        result = attempts[-1][2]
        point_residuals = instance._calculate_residuals(instance.prev_rects, points, np.ones(points.shape[1]))
        row = (
            result.status, sum(item[2].nfev for item in attempts), len(attempts),
            float(0.5 in initial_guess[3:]), float((result.x[3:] - lower[3:]).min()),
            result.cost, result.optimality, np.sqrt(np.mean(point_residuals**2)),
        )
        return rectangle, rectangle.contour.get_data()[:, :4].T, row

    def record(instance, points):
        rectangle, vertices, row = measured_fit(instance, points)
        fits.append([rectangle.a, rectangle.b, rectangle.c])
        corners.append(vertices)
        metrics.append(row)
        digest.update(np.asarray(points.shape, dtype="<i8").tobytes())
        digest.update(points.astype("<f8", copy=False).tobytes())
        if probe:
            clusters.append(points.copy(order="K"))
        return rectangle

    implementation.least_squares = record_solver
    detector._calculate_rectangle = record
    simulation.show_plot = False
    np.random.seed(0)
    simulation.main()
    assert len(fits) == FITS_PER_RUN, len(fits)

    perturbed_corners, perturbed_metrics = [], []
    if probe:
        instance = detector(show_logger_debug=False)
        for points in clusters:
            points[0, 0] = np.nextafter(points[0, 0], np.inf)
            _, vertices, row = measured_fit(instance, points)
            perturbed_corners.append(vertices)
            perturbed_metrics.append(row)
    np.savez(output, fits=fits, corners=corners, metrics=metrics, input_sha256=digest.hexdigest(),
             perturbed_corners=perturbed_corners, perturbed_metrics=perturbed_metrics)


def load(path: Path) -> dict:
    with np.load(path) as result:
        return dict(result)


def report_metrics(label: str, rows: np.ndarray) -> None:
    status, nfev, attempts, floor, lower_gap, _, _, point_rmse = rows.T
    fail = status <= 0
    counts = {int(code): int((status == code).sum()) for code in np.unique(status)}
    print(f"{label}: statuses {counts}, failed {fail.sum()}/{len(rows)} ({floor[fail].sum():.0f} at size floor), "
          f"mean nfev {nfev.mean():.6f}, max nfev {nfev.max():.0f}, retried {(attempts > 1).sum()}, "
          f"within {BOUND_TOLERANCE_M:g} m of a size lower bound {(lower_gap <= BOUND_TOLERANCE_M).sum()}, "
          f"mean point RMSE {point_rmse.mean():.9f} m")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--runs", type=int, default=8)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--csv", type=Path, help="write per-fit data for the first run and its one-ULP probe")
    parser.add_argument("--capture", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.capture:
        capture(args.capture, args.probe)
        return

    args.directory.mkdir(parents=True, exist_ok=True)

    def run(index: int) -> dict:
        path = args.directory / f"run-{index + 1}.npz"
        command = [sys.executable, __file__, str(args.directory), "--capture", str(path)]
        if index == 0:
            command += ["--probe"]
        subprocess.run(command, check=True)
        return load(path)

    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        samples = list(executor.map(run, range(args.runs)))
    digests = {str(sample["input_sha256"]) for sample in samples}
    assert len(digests) == 1, digests
    print(f"Input SHA-256: {digests.pop()}")
    for index, sample in enumerate(samples, start=1):
        report_metrics(f"Run {index}", sample["metrics"])

    changed_any = np.zeros(FITS_PER_RUN, dtype=bool)
    max_shift = 0.0
    for left, right in combinations(samples, 2):
        changed_any |= np.any(left["fits"] != right["fits"], axis=(1, 2))
        shift = np.linalg.norm(left["corners"] - right["corners"], axis=2).max()
        max_shift = max(max_shift, shift)
    print(f"All {args.runs * (args.runs - 1) // 2} process pairs: {changed_any.sum()}/{FITS_PER_RUN} "
          f"distinct fits differ, max corner shift {max_shift:.9g} m")

    first = samples[0]
    report_metrics("One-ULP fits", first["perturbed_metrics"])
    shifts = np.linalg.norm(first["corners"] - first["perturbed_corners"], axis=2).max(axis=1)
    print(f"One ULP: {(shifts > 1e-3).sum()}/{FITS_PER_RUN} shifts > 1 mm, "
          f"max {shifts.max():.9g} m (fit {shifts.argmax() + 1})")

    if args.csv:
        with args.csv.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["fit", *METRICS, *(f"perturbed_{name}" for name in METRICS), "max_corner_shift_m"])
            for index, (row, perturbed, shift) in enumerate(
                zip(first["metrics"], first["perturbed_metrics"], shifts), start=1
            ):
                writer.writerow([index, *row, *perturbed, shift])


if __name__ == "__main__":
    main()
