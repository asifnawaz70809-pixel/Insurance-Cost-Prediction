import pandas as pd

df = pd.read_csv('insurance.csv')
print("=== Phase 1 ===")
print("Shape /n" ,df.shape)
print("Information /n " ,df.info())
print("Description /n " , df.describe())
print("Insull /n", df.isnull().sum())

print("=== Phase 2 - EDA ===")
print(df.groupby("smoker")["charges"].mean())
print(df.groupby("sex")["charges"].mean())
print(df.groupby("region")["charges"].mean())

print(" Bonus Visualization ")
import matplotlib.pyplot as plt 
plt.scatter(df["age"],df["charges"])
plt.xlabel("Age")
plt.ylabel("charges")
plt.title("Age vs Charges")
plt.show()

print("=== Phase 3 - Encoding ===")
# check unique values
print(df["sex"].unique())
print(df["smoker"].unique())
print(df["region"].unique())

# so we apply one-hot Encoding 
df_encode = pd.get_dummies(
                           df,
                           columns=["sex", "smoker", "region"],
                           drop_first=True
)
print(df_encode.head())
print(df_encode.info())
print(df_encode.shape)

print("=== Phase 4 - Feature Engineering ===")
# Feature 1
df_encode["age_bmi"] = (
    df_encode["age"] *
    df_encode["bmi"]
)

df_encode["age_smoker"] = (
    df_encode["age"] *
    df_encode["smoker_yes"]
)

df_encode["age_bmi_smoker"] = (
    df_encode["age"]*
    df_encode["bmi"]*
    df_encode["smoker_yes"]
)

print(df_encode.head())
print(df_encode.shape)

print("=== Phase 5 - Correlation Analysis ===")
# Correlation With Charges 
correlation = df_encode.corr(numeric_only=True)["charges"]
print(correlation.sort_values(ascending=False))

print("=== Phase 6 - Feature Selection ===")
X = df_encode.drop("charges", axis=1)
y = df_encode["charges"]
print("X shape = ",X.shape)
print("Y shape = ",y.shape)
print("\n Features :")
print(X.columns)

print("=== Phase 7 - Train-Test Split ===")
from sklearn.model_selection import train_test_split

X_train , X_test , y_train, y_test = train_test_split(
                                                   X , y,
                                                   test_size=0.20,
                                                   random_state=42
)
print("X_train = ", X_train.shape)
print("X_test  = ", X_test.shape)
print("Y_train = ", y_train.shape)
print("Y_test  = ", y_test.shape)

print("=== Phase 8 - Model Training ===")
from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X_train, y_train)
print("Model Training Completed Successfully")

# Check Intercept & Coefficients
print("== Intercept ==")
print(model.intercept_)
print("== cofficient ==")
print(model.coef_)

print("=== Phase 9 - Prediction & Evaluation ===")
y_pred = model.predict(X_test)
print(y_pred[:10])
print("\n=== Actual vs Predicted ===")
print("\n= Actual =")
print(y_test.values[:10])
print("\n= Predicted =")
print(y_pred[:10])

print("|||= Final Evaluation =|||")
from sklearn.metrics import r2_score , mean_absolute_error, mean_squared_error
print("=== Final Evaluation ===")
r2 = r2_score(y_test , y_pred)
mae = mean_absolute_error(y_test,y_pred)
mse = mean_squared_error(y_test, y_pred)
print("R2_Score = ",r2)
print("MAE      = ",mae)
print("MSE      = ",mse)