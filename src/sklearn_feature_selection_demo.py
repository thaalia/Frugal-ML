from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline

from energy_tracking import run_with_codecarbon, print_comparison

RANDOM_STATE = 42


def evaluate_model(X, y, model, name="model"):
    """
    Evaluate a model using 5-fold cross-validation and return the mean accuracy.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    print(f"{name} - mean accuracy: {scores.mean():.4f} (+/- {scores.std():.4f})")
    return scores.mean()


def main():
    # Load dataset
    data = load_breast_cancer()
    X = data.data
    y = data.target
    feature_names = data.feature_names
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")

    # Baseline model (all features)
    baseline_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    def run_baseline():
        return evaluate_model(X, y, baseline_model, name="Baseline RF")

    baseline_acc, baseline_emissions = run_with_codecarbon(
        run_baseline,
        project_name="sklearn_fs_baseline",
    )

    # Feature selection (frugal method): keep top-k features
    k = 10
    frugal_model = Pipeline(
        steps=[
            ("select", SelectKBest(score_func=f_classif, k=k)),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=None,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    def run_frugal():
        return evaluate_model(X, y, frugal_model, name="Frugal RF (FS)")

    frugal_acc, frugal_emissions = run_with_codecarbon(
        run_frugal,
        project_name="sklearn_fs_frugal",
    )

    # Fit selector once on full data for interpretability (not used in CV)
    selector_for_report = SelectKBest(score_func=f_classif, k=k).fit(X, y)
    selected_features = feature_names[selector_for_report.get_support()]
    print(f"Selected {k} features: {selected_features}")

    # Comparison summary (CodeCarbon)
    print_comparison(
        title="Sklearn feature selection (classification)",
        metric_name="accuracy",
        baseline_metric=baseline_acc,
        baseline_emissions=baseline_emissions,
        frugal_metric=frugal_acc,
        frugal_emissions=frugal_emissions,
    )

if __name__ == "__main__":
    main()
