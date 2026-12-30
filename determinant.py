"""Determinant and inverse-norm tail checks. See pages 6 and 7 of the note."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
from scipy.special import gammaln, hyp2f1
from scipy.linalg import eigvalsh
from simulate import normal

def eta_mean(m):
    # beta substitution in the second moment of Bajaj's chi-circle.
    return (2*m+1)*np.exp(gammaln(m+.5)-gammaln(.5)-gammaln(m+1))*hyp2f1(-.5,m,m+1,-1.)

def log_z_ratio(n,beta):
    # log(n Z_{n-1,beta}/Z_{n,beta}), unordered eigenvalues
    return (np.log(n)-.5*np.log(2*np.pi)+(.5+beta*(n-1)/2)*np.log(beta/2)
            +gammaln(1+beta/2)-gammaln(1+beta*n/2))

def log_det_moment(r,beta):
    """log E |det M_r|^beta for off-diagonal variance one."""
    if r==0:return 0.
    m,odd=divmod(r,2)
    logprod=np.log(np.arange(3,2*(m+odd),2,dtype=float)).sum()
    if beta==1:
        return logprod+np.log(2/np.sqrt(np.pi) if odd else eta_mean(m))
    return 2*logprod+(0 if odd else np.log(r+1))

def tail_h(n,beta):
    return 2*np.sqrt(n)*np.exp(log_z_ratio(n,beta)+log_det_moment(n-1,beta))

def overlap(n,k,beta):
    a,b=beta*k/2,beta*n/2
    return np.exp(gammaln(a+.5)-gammaln(a)+gammaln(b)-gammaln(b+.5))

def test_det(beta):
    rng=np.random.default_rng(184+beta)
    worst=0
    for j in range(36):
        n=10
        u=np.linalg.qr(normal(rng,(n,n),beta))[0]
        eig=np.linspace(.3,2,n)*rng.choice([-1,1],n)
        H=(u*eig)@u.conj().T
        G=H@H
        for k in (1,2,5,n):
            P=np.diag([1.]*k+[0.]*(n-k))
            root=1/eigvalsh(P,G)[-1]
            exact=np.linalg.norm(np.linalg.inv(H)[:k,:],ord=2)
            worst=max(worst,abs(root**(-.5)-exact))
            if k==1:
                cofactor=np.linalg.det(G[1:,1:]).real/abs(np.linalg.det(H))**2
                worst=max(worst,abs(cofactor-exact**2))
    print('maximum root or cofactor discrepancy',worst)
    assert worst<1e-10

def direct(beta,N=1000000):
    rng=np.random.default_rng(18338+beta)
    n=3
    sums=np.zeros(4)
    b_rng=np.random.default_rng(2410+beta)
    query_count=0
    moments=np.zeros(2)
    threshold=100.
    for start in range(0,N,20000):
        size=min(N-start,20000)
        raw=normal(rng,(size,n,n),beta)
        M=(raw+raw.conj().transpose(0,2,1))/np.sqrt(2)
        det=np.abs(np.linalg.det(M[:,:2,:2]))**beta
        moments+=np.array([det.sum(),(det**2).sum()])
        lam,U=np.linalg.eigh(M/np.sqrt(n))
        full=1/np.abs(lam).min(axis=1)
        part=np.sqrt(np.sum(np.abs(U[:,0,:]/lam)**2,axis=1))
        kappa=full*np.abs(lam).max(axis=1)
        # k=2 gives beta*k>1 for both ensembles. Test the full norm
        # expression at (1+log 10) times the condition number threshold.
        z=normal(b_rng,(size,n),beta)
        x=(U@(z/lam)[:,:,None])[:,:,0]
        f=np.linalg.norm(x[:,:2],axis=1)/np.linalg.norm(x,axis=1)
        compressed=U[:,:2,:]/lam[:,None,:]
        d=np.sqrt(np.linalg.eigvalsh(compressed@compressed.conj().transpose(0,2,1))[:,-1])/full
        query_count+=np.count_nonzero(kappa*(d/f+np.log(10))>threshold*(1+np.log(10)))
        sums+=np.array([(full>threshold).sum(),(part>threshold).sum(),
                        (kappa>threshold).sum(),(part*np.abs(lam).max(axis=1)>threshold).sum()])
    target=np.exp(log_det_moment(2,beta))
    print('E |det M2|^beta, exact vs sampled',target,moments[0]/N,'SE',np.sqrt((moments[1]/N-(moments[0]/N)**2)/N))
    expect=tail_h(3,beta)
    print('H3 tail coefficient, limit vs t=100',expect,threshold*sums[0]/N)
    print('H3 projected tail coefficient, limit vs t=100',expect*overlap(3,1,beta),threshold*sums[1]/N)
    print('Projected/full tail ratio, limit vs H3 vs B3',overlap(3,1,beta),sums[1]/sums[0],sums[3]/sums[2])
    print('Counts at threshold (H, projected H, B, projected B)',sums.astype(int))
    print('k=2 rescaled matrix tail count and ratio to condition-number tail',query_count,query_count/sums[2])
    assert abs(query_count/sums[2]-1)<.04
    assert abs(moments[0]/N-target)<6*np.sqrt((moments[1]/N-(moments[0]/N)**2)/N)
    for measured,want in zip(threshold*sums[:2]/N,[expect,expect*overlap(3,1,beta)]):
        assert abs(measured-want)<6*np.sqrt(want*threshold/N)

if __name__=='__main__':
    assert np.isclose(eta_mean(1),2*np.sqrt(2)-1)
    for beta in (1,2):
        print('beta',beta)
        test_det(beta)
        direct(beta)
        for n in (3,4,63,64,255,256,257,512):
            print('n',n,'inverse tail coefficient for H divided by n',tail_h(n,beta)/n)
