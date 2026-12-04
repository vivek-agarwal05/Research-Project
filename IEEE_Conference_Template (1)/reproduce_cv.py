import pandas as pd, numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.model_selection import StratifiedKFold,cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier
from sklearn.svm import SVC
p='/mnt/data/iot_traffic_data.csv';df=pd.read_csv(p)
features=['Device_Type','Src_Port','Dst_Port','Protocol','Packet_Size','Flags','Payload','Activity'];X=df[features];y=df.Label
cat=['Device_Type','Protocol','Flags','Activity'];num=['Src_Port','Dst_Port','Packet_Size','Payload']
pre=ColumnTransformer([('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('ohe',OneHotEncoder(handle_unknown='ignore'))]),cat),('num',Pipeline([('imp',SimpleImputer(strategy='median')),('sc',StandardScaler())]),num)])
models={'Logistic Regression':LogisticRegression(max_iter=1000),'Decision Tree':DecisionTreeClassifier(random_state=42),'Random Forest':RandomForestClassifier(n_estimators=50,random_state=42,n_jobs=1),'Extra Trees':ExtraTreesClassifier(n_estimators=50,random_state=42,n_jobs=1),'RBF SVM':SVC(kernel='rbf')}
scoring=['accuracy','precision','recall','f1','roc_auc','average_precision'];cv=StratifiedKFold(5,shuffle=True,random_state=42); rows=[]
for name,m in models.items():
 r=cross_validate(Pipeline([('prep',pre),('model',m)]),X,y,cv=cv,scoring=scoring,n_jobs=1)
 row={'Model':name};
 for s in scoring: row[s+'_mean']=r['test_'+s].mean();row[s+'_std']=r['test_'+s].std(ddof=1)
 rows.append(row);print(name,[(s,round(row[s+'_mean'],4),round(row[s+'_std'],4)) for s in scoring],flush=True)
pd.DataFrame(rows).to_csv('/mnt/data/5fold_cv_results.csv',index=False)
