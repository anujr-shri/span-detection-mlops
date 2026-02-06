import pandas as pd
from sklearn.model_selection import train_test_split
import logging
import os

log_dir = 'logs'
os.makedirs(log_dir, exist_ok=True)

logger = logging.getLogger("Data-ingestion")
logger.setLevel(logging.DEBUG)

console_handler = logging.StreamHandler()
console_handler.setLevel("DEBUG")

log_file_path = os.path.join(log_dir, "data_ingestion.log")
file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel("DEBUG")

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

def load_data(url: str) -> pd.DataFrame:
    """
    This Function will fetch data from url and store it in pandas dataframe
    """
    try:
        df = pd.read_csv(url)
        logger.debug("Data Sucessfully Loaded from %s", url)
        return df
    except pd.errors.ParserError as p:
        logger.error("unable to parse the data from %s", url)
        raise
    except Exception as e:
        logger.error("Unexpected Error Occour While Fetching the data from %s url", url)
        raise

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    PreProcessing The Data
    """
    try:
        df.drop(columns=["Unnamed: 2", "Unnamed: 3", "Unnamed: 4"], inplace=True)
        df.rename(columns={"v1":"text", "v2":"target"}, inplace=True)
        logger.debug("Sucessfully Preprocess the Data yayayaa")
        return df
    except Exception as e:
        logger.error("Unexpected Error Occur During Preprocessing %s", e)
        raise

def save_data(df: pd.DataFrame, test_size: float, data_dir: str)->None:
    """
    save the data in data/raw folder
    """
    X = df["text"]
    y = df["target"]
    train_data, test_data = train_test_split(df, test_size=test_size, random_state=2)

    try:
        raw_data_path = os.path.join(data_dir, "raw")
        os.makedirs(raw_data_path, exist_ok=True)
        train_data_path = os.path.join(raw_data_path, "train.csv")
        test_data_path = os.path.join(raw_data_path, "test.csv")
        train_data.to_csv(train_data_path, index=False)
        test_data.to_csv(test_data_path, index=False)
        logger.debug("Test and Train are saved to %s", data_dir)

    except Exception as e:
        logger.error("Unexpected Error Occour %s", e)
        raise


def main():
    try:
        url = 'https://raw.githubusercontent.com/vikashishere/Datasets/main/spam.csv'
        test_size = 0.2
        data_dir = './data'
        os.makedirs(data_dir, exist_ok=True)

        df = load_data(url=url)
        final_df = preprocess_data(df)
        save_data(final_df, test_size, data_dir)

        logger.debug("Sucessfully Completed Data Ingestion Step")

    except Exception as e:
        logger.error("Unexpected Error Occoured %s", e)
        raise


if __name__ == '__main__':
    main()
