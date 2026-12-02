from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score
OUT=Path(__file__).resolve().parent
# Regression: Diabetes dataset
d=load_diabetes(as_frame=True); Xtr,Xte,ytr,yte=train_test_split(d.data,d.target,test_size=.2,random_state=42)
models={"Linear Regression":LinearRegression(),"Decision Tree Regressor":DecisionTreeRegressor(max_depth=4,random_state=42),"Random Forest Regressor":RandomForestRegressor(n_estimators=200,random_state=42,n_jobs=-1)}
rows=[]
for name,m in models.items():
 m.fit(Xtr,ytr); p=m.predict(Xte); rows.append([name,mean_absolute_error(yte,p),np.sqrt(mean_squared_error(yte,p)),r2_score(yte,p)])
reg=pd.DataFrame(rows,columns=["Model","MAE","RMSE","R2"]).sort_values("RMSE"); reg.to_csv(OUT/"regression_model_results.csv",index=False); print(reg.to_string(index=False))
# Classification: Breast Cancer Wisconsin dataset
c=load_breast_cancer(as_frame=True); Xtr,Xte,ytr,yte=train_test_split(c.data,c.target,test_size=.2,random_state=42,stratify=c.target)
models={"Logistic Regression":make_pipeline(StandardScaler(),LogisticRegression(max_iter=5000)),"Decision Tree Classifier":DecisionTreeClassifier(max_depth=4,random_state=42),"Random Forest Classifier":RandomForestClassifier(n_estimators=200,random_state=42,n_jobs=-1),"K-Nearest Neighbors":make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=5))}
rows=[]
for name,m in models.items():
 m.fit(Xtr,ytr); p=m.predict(Xte); rows.append([name,accuracy_score(yte,p),precision_score(yte,p),recall_score(yte,p),f1_score(yte,p)])
clf=pd.DataFrame(rows,columns=["Model","Accuracy","Precision","Recall","F1"]).sort_values("F1",ascending=False); clf.to_csv(OUT/"classification_model_results.csv",index=False); print(clf.to_string(index=False))
for df,key,title,ylabel,file in [(reg,"RMSE","Regression Model Comparison","RMSE (lower is better)","regression_comparison.png"),(clf,"F1","Classification Model Comparison","F1 score (higher is better)","classification_comparison.png")]:
 plt.figure(figsize=(7,4)); plt.bar(df.Model,df[key]); plt.ylabel(ylabel); plt.title(title); plt.xticks(rotation=15,ha="right"); plt.tight_layout(); plt.savefig(OUT/file,dpi=150); plt.close()
