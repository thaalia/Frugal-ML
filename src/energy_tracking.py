import warnings

# Silence CodeCarbon GPU/pynvml noise
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    module="codecarbon.core.gpu",
)

from codecarbon import EmissionsTracker as CodeCarbonTracker


def run_with_codecarbon(fn, project_name="experiment", **tracker_kwargs):
    """
    Run a callable 'fn' while tracking emissions with CodeCarbon.
    """
    tracker = CodeCarbonTracker(project_name=project_name, **tracker_kwargs)
    tracker.start()
    try:
        result = fn()
    except Exception:
        tracker.stop()
        raise
    emissions = tracker.stop()
    return result, emissions


def print_comparison(title, metric_name, baseline_metric, baseline_emissions, frugal_metric, frugal_emissions):
    """
    Print a comparison between baseline and frugal methods."""
    print()
    print(f"=== {title} ===")
    print(
        f"Baseline: {metric_name} = {baseline_metric:.4f}, "
        f"emissions = {baseline_emissions:.8f} kgCO2e"
    )
    print(
        f"Frugal:   {metric_name} = {frugal_metric:.4f}, "
        f"emissions = {frugal_emissions:.8f} kgCO2e"
    )
    d_metric = frugal_metric - baseline_metric
    d_em = frugal_emissions - baseline_emissions
    print(f"Δ{metric_name}: {d_metric:+.4f}")
    print(f"Δemissions: {d_em:+.8f} kgCO2e")
