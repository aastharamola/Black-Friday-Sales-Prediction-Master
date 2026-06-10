import pandas as pd
import joblib
from xgboost.sklearn import XGBRegressor
from sklearn.model_selection import train_test_split

def train_model():
    print("Loading data...")
    data = pd.read_csv("https://raw.githubusercontent.com/nanthasnk/Black-Friday-Sales-Prediction/master/Data/BlackFridaySales.csv")
    df = data.copy()

    print("Preprocessing data...")
    gender_map = {'F': 0, 'M': 1}
    age_map = {'0-17': 0, '18-25': 1, '26-35': 2, '36-45': 3, '46-50': 4, '51-55': 5, '55+': 6}
    city_map = {'A': 0, 'B': 1, 'C': 2}

    df['Gender'] = df['Gender'].map(gender_map)
    df['Age'] = df['Age'].map(age_map)
    df['City_Category'] = df['City_Category'].map(city_map)

    df = pd.get_dummies(df, columns=['Stay_In_Current_City_Years'])
    
    df['Product_Category_2'] = df['Product_Category_2'].fillna(0).astype('int64')
    df['Product_Category_3'] = df['Product_Category_3'].fillna(0).astype('int64')

    df = df.drop(["User_ID", "Product_ID"], axis=1)

    X = df.drop("Purchase", axis=1)
    y = df['Purchase']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=123)

    print("Training XGBoost Regressor (this may take a minute)...")
    xgb_reg = XGBRegressor(learning_rate=1.0, max_depth=6, min_child_weight=40, seed=0)
    xgb_reg.fit(X_train, y_train)

    print("Saving model to xgb_model.pkl...")
    joblib.dump(xgb_reg, "xgb_model.pkl")

    joblib.dump(X_train.columns.tolist(), "model_columns.pkl")
    print("Done! Saved xgb_model.pkl and model_columns.pkl")

if __name__ == "__main__":
    train_model()