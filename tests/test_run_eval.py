# tests/test_run_eval.py

import mlflow
import pytest

def test_relevancia_minima():
    client = mlflow.tracking.MlflowClient()
    experiments = [e for e in client.search_experiments() if e.name.startswith("eval_")]
    
    assert experiments, "No experiments with name 'eval_' found"

    for exp in experiments:
        runs = client.search_runs(experiment_ids=[exp.experiment_id])
        assert runs, f"No runs in experiment {exp.name}"

        scores = [r.data.metrics.get("lc_is_correct", 0) for r in runs if "lc_is_correct" in r.data.metrics]
        if scores:
            avg = sum(scores) / len(scores)
            print(f"Average accuracy in {exp.name}: {avg:.2f}")
            assert avg >= 0.8, f"Insufficient accuracy in {exp.name}: {avg:.2f}"
        else:
            pytest.fail(f"No 'lc_is_correct' metrics found in {exp.name}")
