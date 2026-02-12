from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import pandas as pd, numpy as np
df = pd.read_csv("dataset_zscore.csv")
target = 'price'
exclude_cols = [target, 'subject', 'body', 'number_of_images']
X = df.drop(columns=exclude_cols, errors='ignore')
X = X.select_dtypes(include=['float64', 'float32', 'int64', 'int32']).copy()
y = np.log1p(df[target])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = KNeighborsRegressor(n_neighbors=5, weights='distance')
model.fit(X_train, y_train)
y_pred_log = model.predict(X_test)
y_pred = np.expm1(y_pred_log)
y_true = np.expm1(y_test)
r2 = r2_score(y_true, y_pred)
mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))

print("\nKNN Regression (Z-score scaled):")
print(f"R² = {r2:.4f}")
print(f"MAE = {mae:,.0f} VND")
print(f"RMSE = {rmse:,.0f} VND")

i = np.random.randint(0, len(X_test))
print("\nGiá thật:", f"{y_true.iloc[i]:,.0f} VND")
print("Giá dự đoán:", f"{y_pred[i]:,.0f} VND")
print("Sai lệch:", f"{abs(y_true.iloc[i]-y_pred[i]):,.0f} VND")
