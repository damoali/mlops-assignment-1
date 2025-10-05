# train.py

from sklearn.tree import DecisionTreeRegressor
import misc  # Imports the misc.py file

def main():
    # 1. Load Data
    df = misc.load_data()
    
    # 2. Preprocess Data
    X_train, X_test, y_train, y_test = misc.preprocess_data(df)
    
    # 3. Initialize and Train Model
    dt_model = DecisionTreeRegressor(random_state=42)
    dt_model = misc.train_model(dt_model, X_train, y_train)
    
    # 4. Evaluate Model and display the score [cite: 20]
    mse = misc.evaluate_model(dt_model, X_test, y_test)
    
    print(f"Decision Tree Regressor - Average MSE: {mse}")

if __name__ == '__main__':
    main()