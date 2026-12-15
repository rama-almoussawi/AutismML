
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# Load the training and testing data
X_train = pd.read_csv("models/X_train.csv")
X_test = pd.read_csv("models/X_test.csv")

y_train = pd.read_csv("models/y_train.csv")["target"]
y_test = pd.read_csv("models/y_test.csv")["target"]

# Feature Scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Find the optimal value of k
max_k = min(15, len(X_train))

best_accuracy = 0
best_k = 0

accuracy_values = []
k_values = []

for k in range(1, max_k + 1):

    knn = KNeighborsClassifier(n_neighbors=k)

    knn.fit(X_train_scaled, y_train)

    y_pred = knn.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, y_pred)

    accuracy_values.append(accuracy)
    k_values.append(k)

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_k = k

# Train KNN using the optimal value of k
knn = KNeighborsClassifier(n_neighbors=best_k)

knn.fit(X_train_scaled, y_train)

y_pred = knn.predict(X_test_scaled)

# Calculate Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Best k:", best_k)
print("Accuracy score: {}%".format(round(accuracy * 100, 2)))

# Plot the results
plt.plot(k_values, accuracy_values, marker='o')

plt.xlabel('k')
plt.ylabel('Accuracy')
plt.title('KNN - Accuracy vs. k')

plt.show()

# Calculate Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:")
print(cm)

# Display Confusion Matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Traits", "Traits"]
)

display.plot()
plt.title("KNN - Confusion Matrix")
plt.show()

# Classification Report
print("Classification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["No Traits", "Traits"]
))
