import logging
import os
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from nltk.stem.porter import PorterStemmer
from nltk.corpus import stopwords
import string
import nltk

nltk.download('stopwords')
nltk.download('punkt_tab')

logger = logging.getLogger("Data Preprocessing")
logger.setLevel(logging.DEBUG)

console_handler = logging.StreamHandler()
console_handler.setLevel(logging.DEBUG)

log_file_path = os.path.join("logs", "pre_processing.log")
file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel(logging.DEBUG)

formater = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formater)
file_handler.setFormatter(formater)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

def trainform_text(text: str):
    """
    Docstring for tranform_text
    
    :param text: Description
    :type text: str
    Functionality: Tranform the text into lower, tokenizing, removing stopword and stemming.
    """

    ps = PorterStemmer()

    text = text.lower()

    token_text = nltk.word_tokenize(text=text)

    token_text = [word for word in token_text if word.isalnum()]

    token_text = [word for word in token_text if stopwords.words('english') and word not in string.punctuation]

    token_text = [ps.stem(word) for word in token_text]

    return " ".join(token_text)

def preprocess_text(df, text_col='text', target_col='target'):
    """
    In this function we will encode the target coloumn and transform the text coloumn 
    and also remove duplicate
    """

    try:
        label = LabelEncoder()
        df[target_col] = label.fit_transform(df[target_col])
        logger.info("Sucessfully Encoded the target Coloumn")

        df = df.drop_duplicates(keep='first')
        logger.info("Remove the duplicate from df")

        df.loc[:, text_col] = df[text_col].apply(trainform_text)
        logger.info("Tranform the text in text coloumn")

        return df
    except KeyError as e:
        logger.error("Error Occured: %s", e)
        raise
    except Exception as e:
        logger.error("Unexpected Error Occured : %s", e)
        raise
    


def main():
    try:
        train_data = pd.read_csv("./data/raw/train.csv")
        test_data = pd.read_csv("./data/raw/test.csv")
        logger.info("Sucessfully loaded the data from data dir")

        train_data_trans = preprocess_text(train_data)
        test_data_trans = preprocess_text(test_data)
        logger.info("Sucessfully Tranform and Preprocess The Data")

        pre_process_dir = os.path.join("./data", "processed")
        os.makedirs(pre_process_dir, exist_ok=True)

        train_data_trans.to_csv(os.path.join(pre_process_dir, "train.csv"))
        test_data_trans.to_csv(os.path.join(pre_process_dir, "test.csv"))

        logger.info("Sucessfully Save the Data in data preocessed folder")
    except KeyError as e:
        logger.error("Error Occured %s", e)
        raise
    except Exception as e:
        logger.error("Unexpected Error Occured: %s", e)
        raise


if __name__ == "__main__":
    main()