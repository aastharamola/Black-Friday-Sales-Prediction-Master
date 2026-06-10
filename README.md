# Black Friday Sales Predictor

This project predicts the purchase amount of customers during Black Friday sales using an **XGBoost Regressor** machine learning model. It includes a complete data processing pipeline and a modern web interface built with **Streamlit**.

https://github.com/user-attachments/assets/13891f79-f056-411b-ba68-0386318335e2

## 🚀 How to Run the Web App

Follow these simple steps to run the predictor on your local machine:

1. **Install the dependencies:**
   Make sure you have Python installed, then run:
   ```bash
   pip install -r requirements.txt
   ```

2. **Launch the Application:**
   Start the Streamlit server by running:
   ```bash
   python -m streamlit run app.py
   ```
   *(A new tab will automatically open in your browser where you can interact with the app).*

---

## 📂 Project Structure

- **`app.py`**: The Streamlit web application. This is the main file you run to see the user interface.
- **`train_and_save_model.py`**: The core machine learning script. It downloads the dataset, cleans it, trains the XGBoost model, and saves the "brain" of the model.
- **`xgb_model.pkl` & `model_columns.pkl`**: These are the binary (Pickle) files generated after training. The web app uses them to instantly make predictions without needing to retrain the model every time.
- **`Black Friday Sales Prediction.py`**: The raw Exploratory Data Analysis (EDA) script used to visualize data trends.
- **`requirements.txt`**: List of all required Python libraries.
