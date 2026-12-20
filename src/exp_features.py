import pandas as pd,numpy as np,time,sys
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
tr=pd.read_csv('data/train.csv'); te=pd.read_csv('data/test.csv')
y=(tr.attrition=='Yes').astype(int).values
base_feats=[c for c in tr.columns if c not in ('id','attrition')]
cat=[c for c in base_feats if not pd.api.types.is_numeric_dtype(tr[c]) or tr[c].dtype==bool]
for c in cat:
 vals=sorted(tr[c].unique().tolist()); mp={v:i for i,v in enumerate(vals)}
 tr[c]=tr[c].map(mp).astype('int32'); te[c]=te[c].map(mp).astype('int32')
num=[c for c in base_feats if c not in cat]
decimal_cols=['salary_hike_pct','years_at_company','total_working_years','years_since_promotion','overtime_hours_per_week','manager_support_score','burnout_score','engagement_score','work_life_balance_score','last_review_score','perceived_ai_job_risk']
def add_feats(df):
 X=df.copy()
 # decimal digit and floor
 for c in decimal_cols:
  x=X[c].astype(float)
  X[c+'_frac10']=np.floor(x*10+1e-6).astype(int)%10
  X[c+'_floor']=np.floor(x).astype(int)
  X[c+'_frac']=x-np.floor(x)
 # domain
 age=X['age']; inc=X['monthly_income']; jl=X['job_level']; yac=X['years_at_company']; twy=X['total_working_years']; ysp=X['years_since_promotion']
 X['inc_per_level']=inc/(jl+0.1)
 X['inc_per_year']=inc/(twy+1)
 X['inc_per_age']=inc/age
 X['tenure_ratio']=yac/(twy+1)
 X['promo_ratio']=ysp/(yac+1)
 X['yac_minus_ysp']=yac-ysp
 X['twy_minus_yac']=twy-yac
 X['age_minus_twy']=age-twy
 X['prior_per_year']=X['num_prior_companies']/(twy+1)
 X['overtime_x_burnout']=X['overtime_hours_per_week']*X['burnout_score']
 X['overtime_x_commute']=X['overtime_hours_per_week']*X['commute_minutes']
 X['overtime_x_travel']=X['overtime_hours_per_week']*X['business_travel_days_per_year']
 X['burnout_over_engagement']=X['burnout_score']/(X['engagement_score']+0.1)
 X['burnout_over_wlb']=X['burnout_score']/(X['work_life_balance_score']+0.1)
 X['risk_x_burnout']=X['perceived_ai_job_risk']*X['burnout_score']
 X['support_x_engagement']=X['manager_support_score']*X['engagement_score']
 X['wlb_x_engagement']=X['work_life_balance_score']*X['engagement_score']
 X['score_mean']=X[['manager_support_score','burnout_score','engagement_score','work_life_balance_score','last_review_score']].mean(axis=1)
 X['score_min']=X[['manager_support_score','burnout_score','engagement_score','work_life_balance_score','last_review_score']].min(axis=1)
 X['salary_x_level']=X['salary_hike_pct']*jl
 X['perf_x_salary']=X['performance_rating']*X['salary_hike_pct']
 X['stock_x_level']=X['stock_option_level']*jl
 X['training_per_year']=X['training_hours']/(twy+1)
 X['travel_over_overtime']=X['business_travel_days_per_year']/(X['overtime_hours_per_week']+0.1)
 X['age_x_level']=age*jl
 return X
Tr=add_feats(tr); Te=add_feats(te)
allfeats=[c for c in Tr.columns if c not in ('id','attrition')]
folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(tr,y))
trn,val=folds[0]
def run(feats,label,params_extra=None,rounds=3000):
 params=dict(objective='binary',metric='auc',learning_rate=0.05,num_leaves=127,min_child_samples=100,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,reg_lambda=1.0,n_jobs=2,verbosity=-1,seed=42)
 if params_extra: params.update(params_extra)
 t=time.time(); dtr=lgb.Dataset(Tr.iloc[trn][feats],label=y[trn],categorical_feature=[c for c in cat if c in feats])
 dv=lgb.Dataset(Tr.iloc[val][feats],label=y[val],categorical_feature=[c for c in cat if c in feats])
 m=lgb.train(params,dtr,num_boost_round=rounds,valid_sets=[dv],callbacks=[lgb.early_stopping(80,verbose=False),lgb.log_evaluation(0)])
 p=m.predict(Tr.iloc[val][feats],num_iteration=m.best_iteration)
 auc=roc_auc_score(y[val],p)
 print(f'{label}: auc {auc:.6f} iter {m.best_iteration} time {time.time()-t:.1f}',flush=True)
 return m,auc
sets={
 'raw':base_feats,
 'decimal':base_feats+[c+s for c in decimal_cols for s in ['_frac10','_floor','_frac']],
 'domain':allfeats,
}
for k,fs in sets.items():
 run(fs,k)
