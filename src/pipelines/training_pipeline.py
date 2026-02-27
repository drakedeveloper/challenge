from zenml import pipeline
from src.steps.ingest_data import ingest_data
from src.steps.validate_data import validate_data
from src.steps.split_data import split_data
from src.steps.preprocess import preprocess
from src.steps.train import train
from src.steps.evaluate import evaluate
from src.steps.register_model import register_model
from src.steps.export_model import export_model


@pipeline(name="training_pipeline", enable_cache=False)
def training_pipeline(data_dir: str = "./data/raw"):

    # Step 1 — ingest
    raw_data_dir = ingest_data(data_dir=data_dir)

    # Step 2 — validate
    is_valid = validate_data(data_dir=raw_data_dir)

    # Step 3 — split
    train_dir, val_dir, test_dir = split_data(data_dir=raw_data_dir)

    # Step 4 — preprocess
    processed_train_dir, processed_test_dir = preprocess(data_dir=train_dir)

    # Step 5 — train
    model_path, metrics = train(data_dir=processed_train_dir)

    # Step 6 — evaluate
    eval_metrics = evaluate(
        model_path=model_path,
        metrics=metrics,
        data_dir=processed_test_dir
    )

    # Step 7 — register
    model_uri = register_model(
        model_path=model_path,
        eval_metrics=eval_metrics
    )

    # Step 8 — export
    onnx_path = export_model(
        model_path=model_path,
        eval_metrics=eval_metrics
    )