import os
from dotenv import load_dotenv
from src.pipelines.training_pipeline import training_pipeline

load_dotenv()

if __name__ == "__main__":
    os.environ["MLFLOW_TRACKING_URI"]= os.getenv(
        "MLFLOW_TRACKING_URI", "http://localhost:5000"
    )

    print("Starting Prefect Training pipeline...")
    training_pipeline()
    print('Training Pipeline Done!')