exec(open('/tmp/eval.py').read().split('cv=StratifiedKFold')[0])
from sklearn.metrics import *
df2=df.copy();df2['Timestamp']=pd.to_datetime(df2.Timestamp);df2=df2.sort_values('Timestamp');cut=int(len(df2)*.8);train=df2.iloc[:cut];test=df2.iloc[cut:]
models={'Logistic Regression':LogisticRegression(max_iter=2000),'Decision Tree':DecisionTreeClassifier(random_state=42),'Random Forest':RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=1),'Extra Trees':ExtraTreesClassifier(n_estimators=100,random_state=42,n_jobs=1)}
rows=[]
for name,m in models.items():
 pipe=Pipeline([('prep',pre),('model',m)]);pipe.fit(train[features],train.Label);pred=pipe.predict(test[features]);score=pipe.predict_proba(test[features])[:,1]
 row={'Model':name,'Accuracy':accuracy_score(test.Label,pred),'Precision':precision_score(test.Label,pred),'Recall':recall_score(test.Label,pred),'F1':f1_score(test.Label,pred),'ROC_AUC':roc_auc_score(test.Label,score),'PR_AUC':average_precision_score(test.Label,score)}
 rows.append(row);print(row)
pd.DataFrame(rows).to_csv('/mnt/data/temporal_holdout_results.csv',index=False)
