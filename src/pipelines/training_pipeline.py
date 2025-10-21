from prefect import flow, task
import pandas as pd
import mlflow
import os
from dotenv import load_dotenv
import logging
from src.data.make_dataset import make_dataset
from src.features.build_features import build_features
from src.models.train_model import cluster_model, train_model

log_format= '%(asctime)s - %(levelname)s - %(name)s - %(message)s'
logging.basicConfig(format=log_format, level=logging.INFO)

load_dotenv()

@task(name= 'Load Dataset', retries=2)
def make_dataset_task()-> pd.DataFrame:
    file_path= "data/raw/"
    dataset= 'accepted_2007_to_2017.csv'
    return make_dataset(dataset=dataset, file_path=file_path)

@task(name='Preprocess Data')
def preprocess_data_task(df: pd.DataFrame):
    return build_features(df)

@task(name='Cluster Data')
def cluster_data_task(train, test):
    return cluster_model(train, test)

@task(name='Train Model')
def train_model_task(train, test):
    train_model(train, test)


@flow(name= 'Lending club risk cluster Pipeline', log_prints=True)
def training_pipeline():
    logging.info('Starting Classification Pipeline:')

    df= make_dataset_task()
    train, test= preprocess_data_task(df)

    final_train, final_test= cluster_data_task(train, test)

    train_model_task(final_train, final_test)
    
