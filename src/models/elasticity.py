import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

#df = kirana_dataset
def train_elasticity_model(df):
    models = {}

    #for each product group, create demand-price elasticity model, each SKU has its own model
    for product, group in df.groupby("product"):
        group = group.dropna()

        #not understood
        if len(group) < 20:
            continue

        X = group[["price"]]
        y = group["demand"]

        model = LinearRegression()
        model.fit(X, y)

        models[product] = model

    joblib.dump(models, "models/elasticity_model.pkl")
    return models


def load_elasticity_model():
    return joblib.load("models/elasticity_model.pkl")
