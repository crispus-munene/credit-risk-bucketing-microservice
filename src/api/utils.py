from mlflow.client import MlflowClient
import mlflow
import mlflow.pyfunc
import pandas as pd
import pprint
import os
from sklearn.preprocessing import StandardScaler
from dotenv import load_dotenv

load_dotenv()

class MlflowHandler:
    def __init__(self):
        tracking_uri= os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
        self.client= MlflowClient(tracking_uri=tracking_uri)

    def check_mlflow_health(self):
        try:
            experiments= self.client.search_experiments()
            for exp in experiments:
                pprint.pprint(dict(exp), indent=4)
                return 'Service is running and returning experiments'
        except Exception as e:
            return f'Error calling mlflow: {e}'
        
    def load_kmeans_model(self):
        return mlflow.sklearn.load_model(f'models:/cluster-model/Production')
    
    def load_cluster_model(self, cluster_id: int):
        model_name= f'model-cluster-{cluster_id}'
        return mlflow.sklearn.load_model(f'models:/{model_name}/Production')

    def assign_cluster(self, cluster_model, input: pd.DataFrame):
        numerical_columns= input.select_dtypes(exclude='O').columns.tolist()

        scaler= StandardScaler()
        scaled= scaler.fit_transform(input[numerical_columns])
        cluster= cluster_model.predict(scaled)[0]
        return cluster

    def predict_risk(self, cluster_model, input: pd.DataFrame):
        proba= cluster_model.predict_proba(input)[:, 1][0]
        risk_label= "High" if proba >= 0.5 else "Low"
        return risk_label, float(proba)