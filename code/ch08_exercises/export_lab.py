"""Regenerate the offline lab's three examples from the shared benchmark."""

import json
from pathlib import Path

import evaluate as ev
from run_diffusion_benchmark import run_shared_benchmark

PAGE = Path(__file__).resolve().parents[2] / "assets/labs/ch08/index.html"
SAMPLES = ("U01-S10", "U03-S06", "U01-S01")


def curve(values):
    return values.round(5).tolist()


def examples():
    dataset = ev.make_synthetic_dataset()
    criteria = ev.AcceptanceCriteria()
    _, predictions = run_shared_benchmark(dataset=dataset)
    params, _ = ev.tune_classical_baselines(dataset)
    indices = list(dataset.indices("test"))
    for name in SAMPLES:
        i = dataset.sample_ids.index(name)
        row = indices.index(i)
        peaks = dataset.peaks[i]
        target = peaks[-1]
        example = dict(
            name=name, reference=curve(dataset.clean[i]), center=target.center_cm1,
            radius=criteria.search_radius(target),
            threshold=criteria.presence_fraction * target.height,
            threshold_pct=100 * criteria.presence_fraction,
        )
        for condition, outputs in predictions.items():
            observed = dataset.observations[condition][i]
            methods = {"observed": observed}
            for family, settings in params.items():
                methods[family] = ev.apply_baseline(observed[None, :], family, settings)[0]
            methods["diffusion"] = outputs[row]
            results = {}
            for method, values in methods.items():
                result = ev.evaluate_spectrum(
                    dataset.wavenumber, dataset.clean[i], values, peaks, criteria=criteria
                )
                peak = result.peaks[-1]
                residual = values - ev.estimate_baseline(
                    dataset.wavenumber, values, peaks,
                    degree=criteria.baseline_polynomial_degree,
                    exclusion_fwhm=criteria.peak_window_fwhm,
                )
                apex = ev.search_apex(dataset.wavenumber, residual, target, criteria)
                results[method] = dict(
                    y=curve(residual), position=peak.position_error_cm1,
                    width=peak.fwhm_rel_error_pct, area=peak.area_rel_error_pct,
                    missed=peak.status == "missed", flags=result.flags,
                    apex_x=float(dataset.wavenumber[apex]),
                    apex_y=float(residual[apex]),
                    apex_pct=float(100 * residual[apex] / target.height),
                    anomalies=[
                        dict(center=p.truth_center_cm1, flags=p.flags,
                             position_shift=p.position_error_cm1,
                             fwhm_bias=p.fwhm_rel_error_pct, area_bias=p.area_rel_error_pct)
                        for p in result.peaks if p.flags
                    ],
                    false_positions=[p.position_cm1 for p in result.false_peaks],
                )
            example[condition] = results
        yield example


if __name__ == "__main__":
    html = PAGE.read_text(encoding="utf-8")
    marker = '<script type="application/json" id="examples">'
    before, rest = html.split(marker)
    _, after = rest.split("</script>", 1)
    data = json.dumps(list(examples()), separators=(",", ":"), allow_nan=False)
    PAGE.write_text(before + marker + "\n" + data + "\n</script>" + after, encoding="utf-8")
