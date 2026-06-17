import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings ('ignore')

df = sns.load_dataset("titanic")
print(df.head())

print(df.columns)
df.drop(['deck','embark_town', 'class','who','adult_male','alive'], axis=1,
        inplace = True)
df["age"] = df["age"].fillna(df["age"].mean())
df.dropna(subset=["embarked"],inplace=True)
print(df.info())

from sklearn.preprocessing import LabelEncoder
lb = LabelEncoder()

df["sex"] = lb.fit_transform(df["sex"])
df["embarked"] = lb.fit_transform(df["embarked"])
df = df.astype(int)
print(df.head())

x = df.drop("survived", axis =1)
y = df["survived"]

from sklearn.model_selection import train_test_split

X_train, X_test, Y_train, Y_test = train_test_split(x,y, test_size=0.2,
                                                    random_state=42)

from sklearn.linear_model import LogisticRegression
model = LogisticRegression()

model.fit(X_train,Y_train)

y_pred = model.predict(X_test)
print(y_pred)

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print(accuracy_score(Y_test, y_pred))

print(confusion_matrix(Y_test, y_pred))
print(classification_report(Y_test,y_pred))


from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

from sklearn.neighbors import KNeighborsClassifier

knn_model = KNeighborsClassifier(n_neighbors=10)
knn_model.fit(X_train_scaled, Y_train)

y_pred_knn = knn_model.predict(X_test_scaled)
print(accuracy_score(Y_test, y_pred_knn))
print(confusion_matrix(Y_test, y_pred_knn))
print(classification_report(Y_test,y_pred_knn))

from sklearn.naive_bayes import GaussianNB
model_NB =  GaussianNB()

model_NB.fit(X_train, Y_train)

y_pred_NB = model_NB.predict(X_test)
print(y_pred_NB)
print(accuracy_score(Y_test, y_pred_NB))
print(confusion_matrix(Y_test, y_pred_NB))
print(classification_report(Y_test,y_pred_NB))


from sklearn.tree import DecisionTreeClassifier
model_DT = DecisionTreeClassifier(random_state=42)

model_DT.fit(X_train_scaled, Y_train)
y_pred_DT = model_DT.predict(X_test_scaled)
print(y_pred_DT)
print(accuracy_score(Y_test, y_pred_DT))
print(confusion_matrix(Y_test, y_pred_DT))
print(classification_report(Y_test,y_pred_DT))

from sklearn.svm import SVC
model_svm = SVC(kernel='rbf')

model_svm.fit(X_train_scaled,Y_train)
y_svm_pred = model_svm.predict(X_test_scaled)
print(y_svm_pred)
print(accuracy_score(Y_test, y_svm_pred))
print(confusion_matrix(Y_test, y_svm_pred))
print(classification_report(Y_test,y_svm_pred))

# import joblib

# joblib.dump(model, "titanic_model.pkl")
# joblib.dump(lb, "label_encoder.pkl")