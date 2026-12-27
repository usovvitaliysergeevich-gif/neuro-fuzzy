from experiments.csv_workflow import create_demo_csv, run_workflow


def test_csv_workflow_creates_model_scaler_history_and_report(tmp_path):
    csv_path = tmp_path / "demo.csv"
    output_dir = tmp_path / "out"
    create_demo_csv(csv_path, n_samples=60, seed=3)
    result = run_workflow(csv_path, output_dir, epochs=5, lr=0.01)

    assert result["rows"] == 60
    assert result["split"] == (42, 9, 9)
    assert result["test_metrics"]["mse"] >= 0
    assert (output_dir / "demo_model.npz").exists()
    assert (output_dir / "scaler.npz").exists()
    assert (output_dir / "history.csv").exists()
    assert (output_dir / "report.md").exists()
