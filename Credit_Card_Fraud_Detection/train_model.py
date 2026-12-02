import pandas as pd
#Load the credit card dataset
data=pd.read_csv("dataset/creditcard.csv")
#display the first 5 transactions
print(data.head())
#check the dataset information
print("\nDataset information")
print(data.info())
#check the missing values
print("\nmissing values")
print(data.isnull().sum().sum())
#check the duplicate records
print("\nDuplicate records:")
print(data.duplicated().sum())
#count genuine and fraudulent transactions
print("\nTransaction class count")
print(data["Class"].value_counts())
#remove duplicate records
data=data.drop_duplicates()
#display dataset size after rremoving duplicates
print("\nDataset after removing duplicates:")
print(data.shape)
#check duplicates again
print("\nremaining duplicates:")
print(data.duplicated().sum())
#count genuine and fraudulent transactions
print("\nTransaction Distributions:")
print(data["Class"].value_counts())
#Display transaction percentages
print("\nTranscation percentages:")
print(data["Class"].value_counts(normalize=True)*100)
#separate input features and target
X=data.drop("Class",axis=1)
y=data["Class"]
print("\nInput data shape:")
print(X.shape)
print("\nTarget data shape:")
print(y.shape)
from sklearn.model_selection import train_test_split
#split the dataset
X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.2,random_state=42,stratify=y)
print("\ntraining data:",X_train.shape)
print("testing data:",X_test.shape)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,confusion_matrix
#scale transaction features
scaler=StandardScaler()
X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)
#create the machine learning model
model=LogisticRegression(class_weight="balanced",max_iter=2000,solver="lbfgs"
)
#train the model
model.fit(X_train_scaled,y_train)
print("\nmodel training completed successfully")
#predict transactions
y_pred=model.predict(X_test_scaled)
#evaluate the model
print("\nConfusion matrix:")
print(confusion_matrix(y_test,y_pred))
print("\nClassifiaction report:")
print(classification_report(y_test,y_pred))
import joblib

# Save trained model
joblib.dump(model, "fraud_model.pkl")

# Save scaler
joblib.dump(scaler, "scaler.pkl")

print("Model saved successfully!")