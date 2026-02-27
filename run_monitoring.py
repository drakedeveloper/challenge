import os
from dotenv import load_dotenv
load_dotenv()

from src.pipelines.monitoring_pipeline import monitoring_pipeline

if __name__ == "__main__":
    monitoring_pipeline(
        model_path="./models/best_model.pth",
        data_dir="./data/raw",
    )