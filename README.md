import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

np.random.seed(42)

data = {
    "house_size_sqft": np.random.randint(500, 3000, 100),
    "num_rooms": np.random.randint(1, 6, 100),
    "temperature": np.random.randint(18, 40, 100),   # IoT sensor
    "humidity": np.random.randint(30, 80, 100),      # IoT sensor
    "energy_usage": np.random.randint(100, 500, 100),# smart meter
}

df = pd.DataFrame(data)

# price formula (example logic)
df["price"] = (
    df["house_size_sqft"] * 120 +
    df["num_rooms"] * 50000 -
    df["energy_usage"] * 50 +
    np.random.randint(-20000, 20000, 100)
)

df.head()

X = df.drop("price", axis=1)
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)

print("R2 Score:", r2_score(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))

# Example sensor readings from smart home
new_house = [[2000, 3, 28, 50, 250]]
# size, rooms, temperature, humidity, energy usage

predicted_price = model.predict(new_house)

print("Predicted House Price: ₹", int(predicted_price[0]))

