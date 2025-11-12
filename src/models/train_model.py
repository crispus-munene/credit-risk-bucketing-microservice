import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pandas.plotting import scatter_matrix
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from yellowbrick.cluster import KElbowVisualizer
from sklearn.preprocessing import StandardScaler
import logging
from sklearn.compose import ColumnTransformer
from category_encoders import TargetEncoder
from typing import Tuple
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.pipeline import Pipeline
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, confusion_matrix, roc_auc_score, roc_curve
import mlflow
from mlflow.client import MlflowClient
from dotenv import load_dotenv
import os
from mlflow.exceptions import MlflowException

log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s" 
logging.basicConfig(format=log_format, level=logging.INFO)

load_dotenv()
mlflow.set_experiment('lending-club-risk-cluster-classification-experiment')
tracking_uri= os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")

client= MlflowClient(tracking_uri=tracking_uri)

def cluster_model(train: pd.DataFrame, test: pd.DataFrame):
    train= train.copy()

    categorical_columns= train.select_dtypes(include='object').columns.tolist()
    numerical_columns= train.drop('charged_off', axis=1).select_dtypes(exclude='object').columns.tolist()

    train[categorical_columns]= train[categorical_columns].fillna('unknown')
    train[numerical_columns]= train[numerical_columns].fillna(train[numerical_columns].mean())

    X_train= train.drop('charged_off', axis=1)
    y_train= train['charged_off']

    numerical_data= X_train[numerical_columns].copy()
    scaler= StandardScaler()
    scaled_data= scaler.fit_transform(numerical_data)

    model= KMeans()
    visualizer= KElbowVisualizer(model, k=(2, 10), metric='calinski_harabasz', timings=False)
    visualizer.fit(scaled_data)
    best_k= visualizer.elbow_value_
    best_score= visualizer.k_scores_[best_k - 2]
    
    logging.info(f'Optimal number of clusters: {best_score}')
    logging.info(f'Clinski-Harabasz score at {best_k}: {best_score}')

    kmeans= KMeans(n_clusters=2, random_state=42)
    train_clusters= kmeans.fit_predict(scaled_data)

    numerical_data['cluster']= train_clusters

    X_train= X_train.copy()
    X_train['cluster']= numerical_data['cluster']

    categorical_cols= test.select_dtypes(include='object').columns.tolist()
    numerical_cols= test.drop('charged_off', axis=1).select_dtypes(exclude='object').columns.tolist()

    test[categorical_cols]= test[categorical_cols].fillna('unknown')
    test[numerical_cols]= test[numerical_cols].fillna(test[numerical_cols].mean())

    X_test= test.loc[:, test.columns != 'charged_off']
    y_test= test['charged_off']

    numerical_test= X_test[numerical_columns].copy()
    scaled_test= scaler.transform(numerical_test)

    X_test['cluster']= kmeans.predict(scaled_test)

    train= pd.concat([X_train, y_train], axis=1)
    test= pd.concat([X_test, y_test], axis=1)

    logging.info(f'Final clustered training data: {train.shape}')
    logging.info(f'Final clustered test data: {test.shape}')

    os.makedirs('data/processed', exist_ok=True)

    train.to_csv('data/processed/train.csv', index=False)
    test.to_csv('data/processed/test.csv', index=False)

    logging.info('Saved train and test dataset')

    with mlflow.start_run(run_name='cluster-model'):
        mlflow.sklearn.log_model(kmeans, artifact_path='model')
        mlflow.log_param("n_clusters", 2)
        mlflow.set_tag("type", "clustering")

        run_id= mlflow.active_run().info.run_id
        model_uri= f'runs:/{run_id}/model'

        try:
            mlflow.register_model(model_uri, "cluster-model")
        except Exception:
            pass

        latest = client.get_latest_versions("cluster-model", stages=["None"])
        if latest:
            version = latest[0].version
            client.transition_model_version_stage(
                name="cluster-model",
                version=version,
                stage="Production",
                archive_existing_versions=True
            )

    return train, test


def train_model(train: pd.DataFrame, test: pd.DataFrame):

    cluster_ids = [0, 1]
    model_names = ['model-cluster-1', 'model-cluster-2']



    for cluster_id, model_name in zip(cluster_ids, model_names):
        logging.info(f'Training model for cluster {cluster_id}')

        X_train = train.loc[train.cluster == cluster_id].drop(columns=['cluster', 'charged_off'], axis=1)
        y_train = train.loc[train.cluster == cluster_id]['charged_off']
        X_test = test.loc[test.cluster == cluster_id].drop(columns=['cluster', 'charged_off'], axis=1)
        y_test = test.loc[test.cluster == cluster_id]['charged_off']

        categorical_columns= X_train.select_dtypes(include='O').columns.tolist()
        numerical_columns= X_train.select_dtypes(include=['float64', 'int64']).columns.tolist()

        preprocessor= ColumnTransformer(transformers=[
            ('num', StandardScaler(), numerical_columns),
            ('cat', TargetEncoder(cols=categorical_columns), categorical_columns)
        ])

        if cluster_id == 0:
            steps = [
                ('preprocess', preprocessor),
                ('sample', SMOTE(sampling_strategy=1.0, random_state=42)),
                ('model',  XGBClassifier(subsample=0.8, scale_pos_weight=1, reg_lambda=1.0, 
                            reg_alpha= 0.1, n_estimators= 600,min_child_weight=3, 
                            max_depth=7, learning_rate=0.1, gamma=0, colsample_bytree=1.0))
            ]
        else:
            steps = [
                ('preprocess', preprocessor),
                ('model', LGBMClassifier(subsample=0.8, scale_pos_weight=1, reg_lambda=1.0, 
                            reg_alpha= 0.1, num_leaves= 15, n_estimators= 600,min_child_samples=50, 
                            max_depth=5, learning_rate=0.1, colsample_bytree=1.0))
            ]

        pipeline = Pipeline(steps=steps)

        with mlflow.start_run(run_name=f'cluster-{cluster_id}-model'):
            pipeline.fit(X_train, y_train)

            y_pred = pipeline.predict(X_test)
            y_pred_proba = pipeline.predict_proba(X_test)[:, 1]

            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            auc = roc_auc_score(y_test, y_pred_proba)
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)

            # Confusion matrix plot
            df_cm = pd.DataFrame(confusion_matrix(y_test, y_pred),
                                 index=np.unique(y_test), columns=np.unique(y_test))
            df_cm.index.name = 'Actual'
            df_cm.columns.name = 'Predicted'

            plt.figure(figsize=(5, 4))
            sns.heatmap(df_cm, annot=True, cmap='Blues')
            plot_path = f'src/visualization/confusion_matrix_cluster_{cluster_id}.png'
            plt.savefig(plot_path)
            plt.close()

            # Log metrics and artifacts
            mlflow.log_param('cluster-id', cluster_id)
            mlflow.log_param('model-type', 'LogisticRegression')
            mlflow.log_metric('recall', recall)
            mlflow.log_metric('auc', auc)
            mlflow.log_metric('precision', precision)
            mlflow.log_metric('f1-score', f1)
            mlflow.log_metric('accuracy', accuracy)
            mlflow.log_artifact(plot_path)

            mlflow.sklearn.log_model(pipeline, artifact_path='model')

            run_id = mlflow.active_run().info.run_id
            model_uri = f"runs:/{run_id}/model"

            try:
                client.get_registered_model(model_name)
                logging.info(f"Model '{model_name}' already registered.")
            except MlflowException:
                mlflow.register_model(model_uri=model_uri, name=model_name)
                logging.info(f"Registered new model '{model_name}'.")

            try:
                latest_versions = client.get_latest_versions(model_name, stages=['None'])
                if latest_versions:
                    version = latest_versions[0].version
                    client.transition_model_version_stage(
                        name=model_name,
                        version=version,
                        stage='Production',
                        archive_existing_versions=True
                    )
                    logging.info(f"Promoted {model_name} version {version} to Production.")
            except Exception as e:
                logging.warning(f"Could not promote model {model_name}: {e}")
