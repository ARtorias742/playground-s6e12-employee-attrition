import glob,os,numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from scipy.special import expit
tr=pd.read_csv('data/train.csv'); te=pd.read_csv('data/test.csv'); y=(tr.attrition=='Yes').astype(int).values
members=[]
def add(o_path,t_path,prefix):
 if not (os.path.exists(o_path) and os.path.exists(t_path)): return
 try:
  o=np.load(o_path,allow_pickle=False).astype(np.float64).ravel(); t=np.load(t_path,allow_pickle=False).astype(np.float64).ravel()
  if len(o)!=len(y) or len(t)!=len(te) or not np.isfinite(o).all() or not np.isfinite(t).all(): return
  if np.std(o)<1e-8: return
  auc=roc_auc_score(y,o)
  members.append((prefix+'_'+os.path.basename(o_path).replace('_oof.npy',''),auc,o,t))
 except Exception as e: pass
for p in sorted(glob.glob('pubdata/giraffe/*_oof.npy')):
 add(p,p.replace('_oof.npy','_test.npy'),'g')
for p in sorted(glob.glob('pubdata/samet/*_oof.npy')):
 add(p,p.replace('_oof.npy','_test.npy'),'s')
print('total',len(members))
for m in sorted(members,key=lambda x:-x[1])[:20]: print(m[0],round(m[1],6))
# dedupe exact identical OOF arrays
uniq=[]; seen=[]
for m in sorted(members,key=lambda x:-x[1]):
 if m[1]<0.8352: continue
 dup=False
 for o in seen:
  if np.allclose(m[2][:1000],o[:1000],atol=1e-9): dup=True; break
 if not dup: uniq.append(m); seen.append(m[2])
print('selected',len(uniq))
O=np.column_stack([np.clip(m[2],-12,12) for m in uniq]); T=np.column_stack([np.clip(m[3],-12,12) for m in uniq])
# standardize
mu=O.mean(0); sd=O.std(0)+1e-9; O=(O-mu)/sd; T=(T-mu)/sd
folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(O,y))
for C in [0.01,0.03,0.1,0.3]:
 oof=np.zeros(len(y)); tp=np.zeros(len(T))
 for trn,val in folds:
  m=LogisticRegression(C=C,max_iter=300).fit(O[trn],y[trn]); oof[val]=m.decision_function(O[val]); tp+=m.decision_function(T)/5
 print('C',C,'OOF',roc_auc_score(y,oof))
 if C==0.1:
  np.save('oof_combined_stack.npy',oof); np.save('test_combined_stack.npy',tp)
  pd.DataFrame({'id':te.id,'attrition':expit(tp)}).to_csv('submission_combined_stack.csv',index=False)
