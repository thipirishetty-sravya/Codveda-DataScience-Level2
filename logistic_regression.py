import pandas as pd
data = {
    "Hours_Studied": [1, 2, 3, 4, 5, 6, 7, 8],
    "Attendance": [60, 65, 70, 75, 80, 85, 90, 95],
    "Pass": [0, 0, 0, 0, 1, 1, 1, 1]
}
df = pd.DataFrame(data)
print(df)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
X = df[["Hours_Studied", "Attendance"]]
y = df["Pass"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = LogisticRegression()
model.fit(X_train, y_train)
print("Logistic Regression Model Trained Successfully!")
new_student = pd.DataFrame({
    "Hours_Studied": [5],
    "Attendance": [82]
})
prediction = model.predict(new_student)
if prediction[0] == 1:
    print("Prediction : PASS")
else:
    print("Prediction : FAIL")
from sklearn.metrics import accuracy_score
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy :", accuracy)
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)
from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))