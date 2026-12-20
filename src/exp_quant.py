import pandas as pd,numpy as np,time
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
tr=pd.read_csv('data/train.csv'); te=pd.read_csv('data/test.csv')
y=(tr.attrition=='Yes').astype(int).values
base=[c for c in tr.columns if c not in ('id','attrition')]
cat=[c for c in base if not pd.api.types.is_numeric_dtype(tr[c]) or tr[c].dtype==bool]
for c in cat:
 vals=sorted(tr[c].unique().tolist()); mp={v:i for i,v in enumerate(vals)}
 tr[c]=tr[c].map(mp).astype('int32'); te[c]=te[c].map(mp).astype('int32')
num=[c for c in base if c not in cat]
scores=['manager_support_score','burnout_score','engagement_score','work_life_balance_score','last_review_score','perceived_ai_job_risk']
dec=['salary_hike_pct','years_at_company','total_working_years','years_since_promotion','overtime_hours_per_week']
def build(df,mode):
 X=df.copy()
 if 'floor' in mode:
  for c in scores+dec: X[c+'_fl']=np.floor(X[c].astype(float))
 if 'round' in mode:
  for c in scores+dec: X[c+'_rd']=np.round(X[c].astype(float))
 if 'ceil' in mode:
  for c in scores+dec: X[c+'_cl']=np.ceil(X[c].astype(float))
 if 'replace_floor' in mode:
  for c in scores+dec: X[c]=np.floor(X[c].astype(float))
 if 'replace_round' in mode:
  for c in scores+dec: X[c]=np.round(X[c].astype(float))
 if 'intpart' in mode:
  for c in scores+dec:
   x=X[c].astype(float); X[c+'_int']=np.floor(x); X[c+'_dec']=np.round((x-np.floor(x))*10).astype(int)
 return X
folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(tr,y)); trn,val=folds[0]
def run(mode):
 X=build(tr,mode); feats=[c for c in X.columns if c not in ('id','attrition')]
 params=dict(objective='binary',metric='auc',learning_rate=0.06,num_leaves=127,min_child_samples=100,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,reg_lambda=1.0,n_jobs=2,verbosity=-1,seed=42)
 t=time.time(); dtr=lgb.Dataset(X.iloc[trn][feats],label=y[trn],categorical_feature=[c for c in cat if c in feats]); dv=lgb.Dataset(X.iloc[val][feats],label=y[val],categorical_feature=[c for c in cat if c in feats])
 m=lgb.train(params,dtr,3000,valid_sets=[dv],callbacks=[lgb.early_stopping(80,verbose=False)])
 p=m.predict(X.iloc[val][feats],num_iteration=m.best_iteration)
 print(mode,'auc',roc_auc_score(y[val],p),'iter',m.best_iteration,'time',time.time()-t,flush=True)
for mode in ['raw','floor','round','intpart','replace_floor','replace_round']:
 run(mode)
