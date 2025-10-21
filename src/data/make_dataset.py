import pandas as pd
import logging
import kaggle
import os

log_format= '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
logging.basicConfig(format= log_format, level=logging.INFO)

def make_dataset(dataset: str, file_path: str= './'):
    if os.path.exists(os.path.join(file_path, dataset)):
        logging.info('Dataset found, reading to csv:')
        df= pd.read_csv(os.path.join(file_path, dataset), low_memory=False)
    else:
        logging.info('Dataset not found, downloading:')
        api= kaggle.api
        api.dataset_download_files(dataset="mlfinancebook/lending-club-loans-data", path=file_path, quiet=False, unzip=True)
        df= pd.read_csv(os.path.join(file_path, dataset), low_memory=False)

    logging.info(f'Dataset loaded to csv. Dataset shape: {df.shape}')

    return df


