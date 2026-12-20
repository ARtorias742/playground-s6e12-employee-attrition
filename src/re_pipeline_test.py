import pandas as pd,numpy as np,time,os
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
tr=pd.read_csv('data/train.csv'); te=pd.read_csv('data/test.csv')
y=(tr.attrition=='Yes').astype(int).values; n_tr=len(tr)
full=pd.concat([tr.drop(columns=['attrition']),te],ignore_index=True)
NOM=['gender','marital_status','education_level','department','job_role','work_mode','uses_ai_tools_at_work']
NUM=[c for c in te.columns if c not in NOM+['id']]
ONE_DEC=[c for c in NUM if full[c].dtype.kind=='f']
SCORES=['manager_support_score','burnout_score','engagement_score','work_life_balance_score','last_review_score','perceived_ai_job_risk']
STAIR=SCORES+['overtime_hours_per_week']
PAIRS=[('engagement_score','performance_rating'),('overtime_hours_per_week','work_life_balance_score'),('engagement_score','salary_hike_pct')]
INT_PAIRS=[('engagement_score','overtime_hours_per_week'),('burnout_score','overtime_hours_per_week'),('overtime_hours_per_week','perceived_ai_job_risk'),('overtime_hours_per_week','work_mode'),('overtime_hours_per_week','job_level'),('overtime_hours_per_week','performance_rating'),('burnout_score','work_life_balance_score'),('engagement_score','manager_support_score')]
# base numeric features
X=pd.DataFrame(index=full.index)
for c in NUM: X[c]=full[c].astype(float)
for c in ['gender','marital_status','education_level','department','job_role','work_mode']:
 X[c]=pd.factorize(full[c],sort=True)[0].astype(float)
X['uses_ai_tools']=full['uses_ai_tools_at_work'].astype(str).eq('True').astype(float)
EDU={'High School':0,'Bachelors':1,'Masters':2,'PhD':3}; X['education_ord']=full['education_level'].map(EDU).astype(float)
for c in STAIR:
 x=full[c].astype(float); intp=np.floor(x+1e-9); X[c+'_int']=intp; X[c+'_frac']=np.round(x-intp,1); X[c+'_isint']=(X[c+'_frac']==0).astype(float)
for c in ONE_DEC:
 x=full[c].astype(float); X[c+'_int2']=np.floor(x+1e-9); X[c+'_dec']=np.round(x*10).astype(int)%10
# structural features
age=full.age.astype(float); twy=full.total_working_years.astype(float); yac=full.years_at_company.astype(float); ysp=full.years_since_promotion.astype(float)
X['rule_twy_gt']=(twy>age-20+1e-6).astype(float); X['rule_twy_eq']=(np.abs(twy-(age-20))<0.05).astype(float)
X['rule_yac_gt']=(yac>twy+1e-6).astype(float); X['rule_ysp_gt']=(ysp>yac+1e-6).astype(float); X['rule_ysp_eq']=(np.abs(ysp-yac)<0.05).astype(float)
X['age20_twy']=np.clip(np.round(age-20-twy),-5,45)
X['inc_chunk3']=np.floor(full.monthly_income/1000)
X['inc_chunk2']=np.floor(full.monthly_income/100)
# keys for TE
KEYS={}
for c in NUM+NOM: KEYS[c]=pd.factorize(full[c],sort=True)[0].astype(np.int64)
for c in ONE_DEC:
 x=full[c].astype(float)
 KEYS[c+'__int']=pd.factorize(np.floor(x+1e-9))[0].astype(np.int64)
 KEYS[c+'__dec']=pd.factorize(np.round(x*10).astype(int)%10)[0].astype(np.int64)
for a,b in PAIRS:
 KEYS[f'{a}_{b}']=pd.factorize(full[a].astype(str)+'_'+full[b].astype(str))[0].astype(np.int64)
for a,b in INT_PAIRS:
 va=(np.floor(full[a].astype(float)).astype(int).astype(str) if full[a].dtype.kind=='f' else full[a].astype(str))
 vb=(np.floor(full[b].astype(float)).astype(int).astype(str) if full[b].dtype.kind=='f' else full[b].astype(str))
 KEYS[f'{a}_{b}_int']=pd.factorize(va+'_'+vb)[0].astype(np.int64)
# extra tokens for rule pairs? 
KEYS['workmode_otint']=pd.factorize(full['work_mode'].astype(str)+'_'+np.floor(full['overtime_hours_per_week']).astype(int).astype(str))[0].astype(np.int64)
print('keys',len(KEYS),'base cols',X.shape[1])
def logit(p):
 p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p))
def rate(kf,yf,ka,m,prior):
 size=max(kf.max(),ka.max())+1
 s=np.bincount(kf,weights=yf,minlength=size); n=np.bincount(kf,minlength=size)
 return ((s+m*prior)/(n+m))[ka]
folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(np.zeros(n_tr),y))
def make_te(trn, apply_rows, inner_seed, m=20, inner=5):
 prior=y[trn].mean(); out_tr=np.zeros((len(trn),len(KEYS)),np.float32); outs=[np.zeros((len(r),len(KEYS)),np.float32) for r in apply_rows]
 inn=list(StratifiedKFold(inner,shuffle=True,random_state=inner_seed).split(np.zeros(len(trn)),y[trn]))
 for j,key in enumerate(KEYS.values()):
  ktr=key[trn]
  for a,b in inn: out_tr[b,j]=rate(ktr[a],y[trn][a],ktr[b],m,prior)
  for o,rows in zip(outs,apply_rows): o[:,j]=rate(ktr,y[trn],key[rows],m,prior)
 cols=['te_'+k for k in KEYS]
 return pd.DataFrame(logit(out_tr),columns=cols), [pd.DataFrame(logit(o),columns=cols) for o in outs]
# test fold0
trn,val=folds[0]; te_idx=np.arange(n_tr,len(full))
t=time.time(); te_tr,(te_va,te_te)=make_te(trn,[val,te_idx],42); print('te time',time.time()-t,flush=True)
Xtr=pd.concat([X.iloc[trn].reset_index(drop=True),te_tr],axis=1)
Xva=pd.concat([X.iloc[val].reset_index(drop=True),te_va],axis=1)
# lgb shallow with TE
def run_lgb(params,label):
 t=time.time(); dtr=lgb.Dataset(Xtr,label=y[trn]); dv=lgb.Dataset(Xva,label=y[val])
 m=lgb.train(params,dtr,num_boost_round=1500,valid_sets=[dv],callbacks=[lgb.early_stopping(60,verbose=False)])
 p=m.predict(Xva,num_iteration=m.best_iteration)
 print(label,'auc',roc_auc_score(y[val],p),'iter',m.best_iteration,'time',time.time()-t,flush=True)
base=dict(objective='binary',metric='auc',learning_rate=0.03,num_leaves=4,min_child_samples=100,subsample=0.8,subsample_freq=1,colsample_bytree=0.6,reg_lambda=5.0,n_jobs=2,verbosity=-1,seed=42)
p=dict(base); p['num_leaves']=4; p['learning_rate']=0.05
run_lgb(p,'lgb leaves4')
