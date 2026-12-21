"""
Train and evaluate churn classifiers. Run from repository root:
    python src/train.py
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score)
from sklearn.inspection import permutation_importance

ROOT=Path(__file__).resolve().parents[1]
df=pd.read_csv(ROOT/"data/raw/customer_churn_synthetic.csv")
X=df.drop(columns="churn"); y=df["churn"]
X_tv,X_test,y_tv,y_test=train_test_split(X,y,test_size=.20,random_state=42,stratify=y)
X_train,X_val,y_train,y_val=train_test_split(X_tv,y_tv,test_size=.1875,random_state=42,stratify=y_tv)
num=["tenure_months","monthly_charges","support_tickets_90d","autopay_enabled",
     "paperless_billing","senior_citizen","has_dependents","satisfaction_score"]
cat=["contract_type","internet_service","payment_method"]
prep=ColumnTransformer([
 ("num",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),num),
 ("cat",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),
                  ("onehot",OneHotEncoder(handle_unknown="ignore"))]),cat)])
models={
 "Logistic Regression":LogisticRegression(max_iter=1500,class_weight="balanced",random_state=42),
 "Random Forest":RandomForestClassifier(n_estimators=350,min_samples_leaf=3,max_features="sqrt",
                                        class_weight="balanced_subsample",random_state=42,n_jobs=-1),
 "Gradient Boosting":HistGradientBoostingClassifier(max_iter=180,learning_rate=.08,
                                                     max_leaf_nodes=15,l2_regularization=1.0,
                                                     random_state=42)}
threshold_grid=np.linspace(.15,.75,121)
rows=[]; fitted={}
for name,est in models.items():
    pipe=Pipeline([("prep",prep),("model",est)]).fit(X_train,y_train)
    pv=pipe.predict_proba(X_val)[:,1]
    threshold=max(threshold_grid,key=lambda t:f1_score(y_val,(pv>=t).astype(int)))
    pt=pipe.predict_proba(X_test)[:,1]; pred=(pt>=threshold).astype(int)
    rows.append({"Model":name,"Threshold":float(threshold),
        "Accuracy":accuracy_score(y_test,pred),"Precision":precision_score(y_test,pred,zero_division=0),
        "Recall":recall_score(y_test,pred,zero_division=0),"F1":f1_score(y_test,pred,zero_division=0),
        "ROC-AUC":roc_auc_score(y_test,pt),"PR-AUC":average_precision_score(y_test,pt)})
    fitted[name]=(pipe,threshold)
metrics=pd.DataFrame(rows).sort_values("ROC-AUC",ascending=False)
(ROOT/"results").mkdir(exist_ok=True); metrics.to_csv(ROOT/"results/model_metrics.csv",index=False)
best=metrics.iloc[0]["Model"]; pipe,threshold=fitted[best]
(ROOT/"models").mkdir(exist_ok=True)
joblib.dump(pipe,ROOT/"models/best_model.joblib")
(ROOT/"models/decision_threshold.json").write_text(json.dumps({"model":best,"threshold":threshold},indent=2))
imp=permutation_importance(pipe,X_test,y_test,n_repeats=8,random_state=42,scoring="roc_auc",n_jobs=-1)
pd.DataFrame({"feature":X.columns,"importance_mean":imp.importances_mean,
              "importance_std":imp.importances_std}).sort_values("importance_mean",ascending=False).to_csv(
                  ROOT/"results/permutation_importance.csv",index=False)
print(metrics.to_string(index=False))
print("Best model:",best,"threshold:",round(threshold,3))
