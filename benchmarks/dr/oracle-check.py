"""Independent CPU NumPy/SciPy exact small-cohort score oracle."""
import sys,subprocess
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
X=np.loadtxt(sys.argv[1]);Y=np.loadtxt(sys.argv[2]);k=10;n=len(X)
h=cdist(X,X);l=cdist(Y,Y)
np.fill_diagonal(h,np.inf);np.fill_diagonal(l,np.inf)
hi=np.argsort(h,kind="stable",axis=1)[:,:k]
lo=np.argsort(l,kind="stable",axis=1)[:,:k]
recall=sum(len(set(a)&set(b)) for a,b in zip(hi,lo))/(n*k)
def trust(other,knn):
    r=0
    for i,row in enumerate(knn):
        for j in row:r+=max(int(np.count_nonzero(other[i]<other[i,j]))+1-k,0)
    return 1-2*r/(n*k*(2*n-3*k-1))
iu=np.triu_indices(n,k=1)
g=csr_matrix((h[np.arange(n)[:,None],hi].ravel(),(np.repeat(np.arange(n),k),hi.ravel())),shape=(n,n))
geo=dijkstra(g,directed=False)
np.fill_diagonal(l,0.)
ok=np.isfinite(geo)&(geo>0)
vals=[recall,recall-k/(n-1),trust(h,lo),trust(np.where(np.eye(n),np.inf,l),hi),
    spearmanr(h[iu],l[iu]).statistic,spearmanr(geo[ok],l[ok]).statistic]
row=subprocess.check_output([sys.argv[3],sys.argv[1],sys.argv[2],'10','average','-',sys.argv[4]],text=True).splitlines()[1].split('\t')
native=[float(row[i]) for i in [2,3,4,5,6,8]]
assert int(row[9])==np.count_nonzero(ok)
diff=np.abs(np.array(vals)-native)
print(sys.argv[2], 'independent oracle max_abs',diff.max(), 'per_component', diff.tolist())
assert diff.max()<1e-6
