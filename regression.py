import pandas as pd
data = {
    "Area": [1000, 1200, 1500, 1800, 2000],
    "Bedrooms": [2, 2, 3, 3, 4],
    "Price": [50, 60, 75, 90, 100]
}
df = pd.DataFrame(data)
print(df)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
X = df[["Area", "Bedrooms"]]
y = df["Price"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=42
)
model = LinearRegression()
model.fit(X_train, y_train)
print("Model Training Completed!")
new_house = pd.DataFrame({
    "Area": [1600],
    "Bedrooms": [3]
})
predicted_price = model.predict(new_house)
print ("Predicted House Price:", predicted_price[0], "Lakhs")
from sklearn.metrics import mean_squared_error, r2_score
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("Mean Squared Error:", mse)
print("R2 Score:", r2)