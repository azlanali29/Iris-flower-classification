
# from sklearn.datasets import load_iris
# import pandas as pd

# iris = load_iris()

# df = pd.DataFrame(
#     iris.data,
#     columns=iris.feature_names
# )

# df['species'] = iris.target

# df.to_csv('iris_dataset.csv', index=False)

# print("CSV file created successfully!")


# import matplotlib.pyplot as plt

# df.hist(figsize=(10, 8))

# plt.tight_layout()
# plt.show()

# import seaborn as sns
# import matplotlib.pyplot as plt

# sns.scatterplot(
#     x='petal length (cm)',
#     y='petal width (cm)',
#     hue='species',
#     data=df
# )

# plt.show()

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
df = pd.read_csv("iris_dataset.csv")

# Features and Target
X = df.drop("species", axis=1)
y = df["species"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Model
model = KNeighborsClassifier(n_neighbors=3)

# Train Model
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


f1=float(input("Enter the sepal length (cm):"))
f2=float(input("Enter the sepal width (cm):"))
f3=float(input("Enter the petal length (cm):"))
f4=float(input("Enter the petal width (cm):"))

sample=[[f1,f2,f3,f4]]
prediction=model.predict(sample)
print("predicted species=",prediction[0])


species_name={
    0:"setosa",1:"versicolor",2:"virginica"}
print("flower specues:", species_name[prediction[0]])