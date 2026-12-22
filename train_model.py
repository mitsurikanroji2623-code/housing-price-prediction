import os
import pickle

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Step 1: Load the housing dataset
print("Loading housing dataset...")

housing = fetch_california_housing()

X = housing.data
y = housing.target

# Step 2: Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 3: Create the ML model
print("Training the model...")

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# Step 4: Train the model
model.fit(X_train, y_train)

# Step 5: Test the model
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
accuracy = r2_score(y_test, predictions)

print("Model training completed!")
print("Mean Absolute Error:", mae)
print("R2 Score:", accuracy)

# Step 6: Save the model
os.makedirs("model", exist_ok=True)

with open("model/model.pkl", "wb") as file:
    pickle.dump(model, file)

# Save feature names for the API
with open("model/features.pkl", "wb") as file:
    pickle.dump(housing.feature_names, file)

print("Model saved successfully!")
print("Location: model/model.pkl")