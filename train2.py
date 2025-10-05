# train2.py

from sklearn.kernel_ridge import KernelRidge
import misc # Imports the misc.py file

def main():
    # 1. Load Data
    df = misc.load_data()
    
    # 2. Preprocess Data
    X_train, X_test, y_train, y_test = misc.preprocess_data(df)
    
    # 3. Initialize and Train Model
    kr_model = KernelRidge(alpha=1.0) # alpha is a regularization parameter
    kr_model = misc.train_model(kr_model, X_train, y_train)
    
    # 4. Evaluate Model
    mse = misc.evaluate_model(kr_model, X_test, y_test)
    
    print(f"Kernel Ridge Model - Average MSE: {mse}")

if __name__ == '__main__':
    main()