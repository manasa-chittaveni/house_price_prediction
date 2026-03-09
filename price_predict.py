import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Step 1: Load dataset
df = pd.read_csv("house_price_prediction.csv")

# Step 2: Select features (Year) and target (Price)
X = df[["Year"]]
y = df["Price"]

# Step 3: Train model
model = LinearRegression()
model.fit(X, y)

# Step 4: Predict future prices (2025–2030)
future_years = pd.DataFrame({"Year": range(2025, 2031)})
future_pred = model.predict(future_years)

# Step 5: Show predictions
print(pd.DataFrame({"Year": future_years["Year"], "Predicted Price": future_pred}))

# Step 6: Visualization
plt.scatter(df["Year"], df["Price"], color="blue", label="Actual")
plt.plot(df["Year"], model.predict(X), color="red", label="Trend Line")
plt.plot(future_years["Year"], future_pred, color="green", linestyle="--", label="Future Prediction")

plt.xlabel("Year")
plt.ylabel("Price (₹)")
plt.title("Hyderabad House Price Trend & Forecast")
plt.legend()
plt.show()
