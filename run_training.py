import os
from dotenv import load_dotenv
load_dotenv()

from zenml.client import Client
from src.pipelines.training_pipeline import training_pipeline

if __name__ == "__main__":
    client = Client()
    training_pipeline(data_dir="./data/raw")