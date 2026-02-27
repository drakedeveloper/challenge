from zenml import pipeline
from src.steps.collect_inference_data import collect_inference_data
from src.steps.run_evidently_report import run_evidently_report
from src.steps.trigger_decision import trigger_decision
from src.steps.store_monitoring_artifacts import store_monitoring_artifacts


@pipeline(name="monitoring_pipeline", enable_cache=False)
def monitoring_pipeline(
    model_path: str = "./models/best_model.pth",
    data_dir:   str = "./data/raw",
    eval_metrics: dict = None,
):
    if eval_metrics is None:
        eval_metrics = {"run_id": "latest", "test_acc": 0.0}

    # Step 1 — collect inference logs
    inference_log_path = collect_inference_data(
        model_path=model_path,
        data_dir=data_dir,
    )

    # Step 2 — run Evidently drift report
    drift_summary = run_evidently_report(
        inference_log_path=inference_log_path,
        data_dir=data_dir,
        eval_metrics=eval_metrics,
    )

    # Step 3 — decide whether to retrain
    should_retrain = trigger_decision(drift_summary=drift_summary)

    # Step 4 — store all artifacts
    report_path = store_monitoring_artifacts(
        drift_summary=drift_summary,
        should_retrain=should_retrain,
    )