# Import libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
data = pd.read_csv("advertising.csv")

# Display first rows
print(data.head())

# Features and target
X = data[['TV', 'Radio', 'Newspaper']]
y = data['Sales']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Results
print("nActual Values")
print(y_test.values)

print("nPredicted Values")
print(y_pred)

# Accuracy
print("nR2 Score", r2_score(y_test, y_pred))
print("Mean Absolute Error", mean_absolute_error(y_test, y_pred))

# Predict new data
tv = float(input("Enter TV advertising spend "))
radio = float(input("Enter Radio advertising spend "))
news = float(input("Enter Newspaper advertising spend "))

new_prediction = model.predict([[tv, radio, news]])

print("nPredicted Sales", new_prediction[0])

# Plot Actual vs Predicted
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.show()