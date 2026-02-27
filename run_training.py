import os
from dotenv import load_dotenv
load_dotenv()

os.environ["ZENML_STORE_URL"] = os.getenv("ZENML_STORE_URL", "http://zenml:8080")
os.environ["ZENML_STORE_USERNAME"] = os.getenv("ZENML_STORE_USERNAME", "admin")
os.environ["ZENML_STORE_PASSWORD"] = os.getenv("ZENML_STORE_PASSWORD", "admin")

from zenml.client import Client
from src.pipelines.training_pipeline import training_pipeline

if __name__ == "__main__":
    client = Client()
    training_pipeline(data_dir="./data/raw")