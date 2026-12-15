# Required Modules
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load the training and testing data
X_train = pd.read_csv("models/X_train.csv")
X_test = pd.read_csv("models/X_test.csv")

y_train = pd.read_csv("models/y_train.csv")["target"]
y_test = pd.read_csv("models/y_test.csv")["target"]

# Create Random Forest Classifier
Classifier = RandomForestClassifier(random_state=42)

# Train the model
Classifier.fit(X_train, y_train)

# Predict the test data
y_pred = Classifier.predict(X_test)

# Calculate Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy score: {}%".format(round(accuracy * 100, 2)))