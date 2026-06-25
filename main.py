import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
df = pd.read_csv("german.csv", sep=";")
df["Installment_to_Age"] = df["Instalment_per_cent"] / (df["Age_years"] + 1)
df["Amount_per_Month"] = df["Credit_Amount"] / (df["Duration_of_Credit_monthly"] + 1)
X = df.drop("Creditability", axis=1)
y = df["Creditability"]

X = pd.get_dummies(X, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
imputer = SimpleImputer(strategy="median")
X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
model = LogisticRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))
def predict_customer(input_data):
    df_new = pd.DataFrame([input_data])

    df_new["Installment_to_Age"] = df_new["Instalment_per_cent"] / (df_new["Age_years"] + 1)
    df_new["Amount_per_Month"] = df_new["Credit_Amount"] / (df_new["Duration_of_Credit_monthly"] + 1)

    df_new = pd.get_dummies(df_new)
    df_new = df_new.reindex(columns=X.columns, fill_value=0)

    df_new = imputer.transform(df_new)
    df_new = scaler.transform(df_new)

    prob = model.predict_proba(df_new)[0][1]

    print("Probability of Good Credit:", round(prob * 100, 2), "%")

    if prob > 0.5:
        print("APPROVE LOAN ")
    else:
        print("REJECT LOAN ")
from sklearn.metrics import roc_curve
import matplotlib.pyplot as plt
y_prob = model.predict_proba(X_test)[:, 1]

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.plot(fpr, tpr)
plt.plot([0, 1], [0, 1], "--")  # random model line

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.show()
#EXAMPLE INPUT
new_customer = {
    "Account_Balance": 1,
    "Duration_of_Credit_monthly": 24,
    "Payment_Status_of_Previous_Credit": 2,
    "Purpose": 3,
    "Credit_Amount": 5000,
    "Value_Savings_Stocks": 1,
    "Length_of_current_employment": 2,
    "Instalment_per_cent": 3,
    "Sex_Marital_Status": 2,
    "Guarantors": 1,
    "Duration_in_Current_address": 2,
    "Most_valuable_available_asset": 2,
    "Age_years": 25,
    "Concurrent_Credits": 2,
    "Type_of_apartment": 1,
    "No_of_Credits_at_this_Bank": 1,
    "Occupation": 3,
    "No_of_dependents": 1,
    "Telephone": 1,
    "Foreign_Worker": 1
}

predict_customer(new_customer)
