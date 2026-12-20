import glob,os,re,numpy as np,pandas as pd,time
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from scipy.special import logit,expit
tr=pd.read_csv('data/train.csv'); y=(tr.attrition=='Yes').astype(int).values
root='pubdata/giraffe'
files=sorted(glob.glob(root+'/*_oof.npy'))
members=[]
for p in files:
 stem=p.replace('_oof.npy','')
 tp=stem+'_test.npy'
 if not os.path.exists(tp): continue
 try:
  o=np.load(p,allow_pickle=False).astype(np.float64).ravel(); t=np.load(tp,allow_pickle=False).astype(np.float64).ravel()
  if len(o)!=len(y) or len(t)!=299867 or not np.isfinite(o).all() or not np.isfinite(t).all(): continue
  auc=roc_auc_score(y,o)
  members.append((os.path.basename(stem),auc,o,t))
 except Exception as e: print('skip',p,e)
print('members',len(members))
for name,auc,o,t in sorted(members,key=lambda x:-x[1])[:25]: print(name,round(auc,6))
# select all members with auc>0.8358 or top 25
sel=[m for m in sorted(members,key=lambda x:-x[1]) if m[1]>0.8355][:35]
print('sel',len(sel))
# clip logits to avoid extremes
O=np.column_stack([np.clip(m[2],-10,10) for m in sel]); T=np.column_stack([np.clip(m[3],-10,10) for m in sel])
# nested logistic stack by rows using 5fold -> fit on oof pairs to estimate test? For test train final on all OOF and predict T
folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(O,y))
oof_stack=np.zeros(len(y)); test_pred=np.zeros(len(T)); C=0.1
for trn,val in folds:
 m=LogisticRegression(C=C,max_iter=200)
 m.fit(O[trn],y[trn]); oof_stack[val]=m.decision_function(O[val]); test_pred+=m.decision_function(T)/5
print('stack OOF AUC',roc_auc_score(y,oof_stack))
# simple average best v5
# blend check using OOF stack components
# save
np.save('oof_giraffe_stack.npy',oof_stack); np.save('test_giraffe_stack.npy',test_pred)
pd.DataFrame({'id':pd.read_csv('data/test.csv').id,'attrition':expit(test_pred)}).to_csv('submission_giraffe_stack.csv',index=False)
