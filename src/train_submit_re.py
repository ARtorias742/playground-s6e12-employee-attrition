import pandas as pd,numpy as np,time,os,json
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
# reuse feature construction from re_pipeline_test by exec avoiding training part
src=open('re_pipeline_test.py').read().split("# test fold0")[0]
ns={}; exec(src,ns)
tr=ns['tr']; te=ns['te']; full=ns['full']; X=ns['X']; KEYS=ns['KEYS']; y=ns['y']; n_tr=ns['n_tr']; NOM=ns['NOM']; NUM=ns['NUM']; ONE_DEC=ns['ONE_DEC']; PAIRS=ns['PAIRS']; INT_PAIRS=ns['INT_PAIRS']
logit=ns['logit']; rate=ns['rate']; folds=ns['folds']; te_idx=np.arange(n_tr,len(full))
def make_te(trn, apply_rows, inner_seed, m=20, inner=5):
 prior=y[trn].mean(); out_tr=np.zeros((len(trn),len(KEYS)),np.float32); outs=[np.zeros((len(r),len(KEYS)),np.float32) for r in apply_rows]
 inn=list(StratifiedKFold(inner,shuffle=True,random_state=inner_seed).split(np.zeros(len(trn)),y[trn]))
 for j,key in enumerate(KEYS.values()):
  ktr=key[trn]
  for a,b in inn: out_tr[b,j]=rate(ktr[a],y[trn][a],ktr[b],m,prior)
  for o,rows in zip(outs,apply_rows): o[:,j]=rate(ktr,y[trn],key[rows],m,prior)
 cols=['te_'+k for k in KEYS]
 return pd.DataFrame(logit(out_tr),columns=cols), [pd.DataFrame(logit(o),columns=cols) for o in outs]
params=dict(objective='binary',metric='auc',learning_rate=0.08,num_leaves=4,min_child_samples=100,subsample=0.8,subsample_freq=1,colsample_bytree=0.6,reg_lambda=5.0,n_jobs=2,verbosity=-1,seed=42)
oof=np.zeros(n_tr); pred=np.zeros(len(te_idx)); t0=time.time(); aucs=[]
for f,(trn,val) in enumerate(folds):
 te_tr,(te_va,te_te)=make_te(trn,[val,te_idx],42+f)
 Xtr=pd.concat([X.iloc[trn].reset_index(drop=True),te_tr],axis=1)
 Xva=pd.concat([X.iloc[val].reset_index(drop=True),te_va],axis=1)
 Xte=pd.concat([X.iloc[te_idx].reset_index(drop=True),te_te],axis=1)
 dtr=lgb.Dataset(Xtr,label=y[trn]); dv=lgb.Dataset(Xva,label=y[val])
 t=time.time(); m=lgb.train(params,dtr,num_boost_round=1200,valid_sets=[dv],callbacks=[lgb.early_stopping(60,verbose=False)])
 pv=m.predict(Xva,num_iteration=m.best_iteration); pt=m.predict(Xte,num_iteration=m.best_iteration)
 oof[val]=pv; pred+=pt/len(folds); auc=roc_auc_score(y[val],pv); aucs.append(auc)
 print(f'fold {f}: auc {auc:.6f} iter {m.best_iteration} time {time.time()-t:.1f}s total {time.time()-t0:.0f}s',flush=True)
auc=roc_auc_score(y,oof); print('OOF AUC',auc,'folds',aucs,flush=True)
np.save('oof_lgb_re.npy',oof); np.save('test_lgb_re.npy',pred)
sub=pd.DataFrame({'id':te.id,'attrition':pred})
sub.to_csv('submission_lgb_re.csv',index=False)
json.dump({'oof_auc':auc,'fold_auc':aucs},open('cv_lgb_re.json','w'),indent=2)
