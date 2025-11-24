"""
Module created to load data and, if needed, label them in right order.

Also has an implementation of PacientCase class representing single patient in
training, validiation and test set of data.
"""
import pandas as pd

def load_data():
    df = pd.read_csv('cardio_train.csv')
    return (df.head(), df.info())


def discretise_data(df):
    continuous_cols = ["age", "weight", "height", "ap_hi", "ap_lo"]
    for col in continuous_cols:
        df[col + '_bin'] = pd.qcut(df[col], q=4, labels=False, duplicates="drop")
    df = df.drop(columns=continuous_cols)
    return df


loaded_data = load_data()
discr_data = discretise_data(loaded_data)
