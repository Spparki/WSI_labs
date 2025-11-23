"""
Module created to load data and, if needed, label them in right order.

Also has an implementation of PacientCase class representing single patient in
training, validiation and test set of data.
"""
import pandas as pd

def load_data():
    df = pd.read_csv('cardio_train.csv')
    return (df.head(), df.info())


print(load_data())
