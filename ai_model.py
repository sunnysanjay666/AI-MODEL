import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Dataset
data = {
    "hours_studied":[1,2,3,4,5,6,7,8],
    "pass":[0,0,0,0,1,1,1,1]
}

df = pd.DataFrame(data)

X = df[["hours_studied"]]
y = df["pass"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)

# Create model
model = LogisticRegression()

# Train model
model.fit(X_train,y_train)

# Prediction
predictions = model.predict(X_test)

print("Predictions:", predictions)

# Accuracy
accuracy = accuracy_score(y_test,predictions)

