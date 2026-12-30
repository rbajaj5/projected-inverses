"""Reproduce the GOE/GUE projection experiment using exact finite-dimensional sampling."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
from pathlib import Path
from multiprocessing import Pool
import argparse, math, time
import numpy as np
from scipy.linalg import eigvalsh_tridiagonal
from scipy.special import gammaln

# One row per matrix, columns in rank order. H is Wigner normalized, B=H/||H||.
FIELDS = ('ratio','projected_fraction','amplification_over_kappa','vector_over_sqrt_n',
          'conditional_mean_vector_over_sqrt_n','kappa_over_n','inverse_stable_rank',
          'amplification_over_n','solution_over_sqrt_n')
SETTINGS = [(64,4000),(256,12000),(512,3000)]
ROOT = Path(__file__).resolve().parent
SEED = 261245795
BLOCK = 250

def normal(rng, shape, beta):
    a = rng.standard_normal(shape)
    if beta==2:
        a = (a+1j*rng.standard_normal(shape))/math.sqrt(2.)
    return a

def spectrum(rng,n,beta):
    # Dumitriu-Edelman Hermite model for the eigenvalues ONLY.
    d = rng.standard_normal(n)*math.sqrt(2)
    e = np.sqrt(rng.chisquare(beta*np.arange(n-1,0,-1)))
    return eigvalsh_tridiagonal(d,e,lapack_driver="sterf",check_finite=False)/math.sqrt(n*beta)

def conditional_vector(weights,beta,n,step=0.25):
    # weights are squared relative singular values. Integrate out uniform b.
    # Exact rank-one cases. Lengths of real/complex Gaussian vectors separate from directions.
    logc = gammaln(beta*n/2) - gammaln((beta*n-1)/2) - 0.5*math.log(n)
    if len(weights)==1:
        return np.inf if beta==1 else math.exp(logc)*math.sqrt(math.pi)
    if not (weights[1]>0): raise ArithmeticError("Insufficient precision in second eigenvalue")
    stop=max(28., -math.log(weights[1]) + 25.)
    z = np.arange(-28.,stop+step,step)
    terms = np.log1p(np.exp(2*z[:,None])*weights[None,:]).sum(axis=1)
    return math.exp(logc)*2/math.sqrt(math.pi)*step*np.exp(z-0.5*beta*terms).sum()

def sample_spectral(rng,n,beta,ks):
    lam=spectrum(rng,n,beta)
    a=np.abs(lam)
    m=a.min()
    kappa=a.max()/m
    # Rows of the eigenbasis restricted to the projector. A Haar draw is
    # independent of the spectrum. Column phases of the QR cancel.
    U=np.linalg.qr(normal(rng,(n,ks[-2]),beta),mode="reduced")[0].conj().T
    b=normal(rng,n,beta)
    b/=np.linalg.norm(b)
    rel=m/lam
    x=rel*b
    normx=np.linalg.norm(x)
    T=U*rel[None,:]
    gram=T@T.conj().T
    proj2=np.cumsum(np.abs(T@b)**2)
    result=np.empty((len(ks),len(FIELDS)))
    for j,k in enumerate(ks):
        if k==n:
            vals=np.sort(rel**2)[::-1]
            target=normx
        else:
            vals=np.linalg.eigvalsh(gram[:k,:k])[::-1]
            vals=np.maximum(vals,0.)
            target=math.sqrt(proj2[k-1])
        ratio=math.sqrt(vals[0])
        fraction=target/normx
        assert 0<ratio<=1+1e-10 and 0<fraction<=1+1e-10
        v=ratio/target/math.sqrt(n)
        result[j]=[ratio,fraction,ratio/fraction,v,
                   conditional_vector(vals/vals[0],beta,n),kappa/n,
                   np.dot(rel,rel),ratio/fraction*kappa/n,normx*kappa/math.sqrt(n)]
    return result

def block(args):
    n,beta,index,number=args
    ks=sorted(set([k for k in [1,2,4,8,16,32,64] if k<n]+[n]))
    rng=np.random.default_rng(np.random.SeedSequence([SEED,n,beta,index]))
    return (n,beta,index,ks,np.stack([sample_spectral(rng,n,beta,ks) for _ in range(number)]))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--quick',action='store_true',help='Use 100 samples per cell, saved separately.')
    args=ap.parse_args()
    start=time.monotonic()
    with Pool(args.workers) as pool:
        for n,total in SETTINGS:
            if args.quick: total=100
            jobs=[(n,beta,j,min(BLOCK,total-j*BLOCK)) for j in range(math.ceil(total/BLOCK)) for beta in (1,2)]
            records={1:[],2:[]}
            for _,beta,index,ks,a in pool.imap(block,jobs):
                records[beta].append(a)
                if index%8==0 and beta==2:
                    print('n',n,'blocks per ensemble',index+1,'elapsed',round(time.monotonic()-start,1),flush=True)
            for beta in (1,2):
                filename=('quick_' if args.quick else '')+f'draws_{n}_{beta}.npz'
                np.savez_compressed(ROOT/filename,ks=ks,fields=FIELDS,draws=np.concatenate(records[beta]))
            print('completed',n,total,'per ensemble in',round(time.monotonic()-start,1),'seconds cumulative',flush=True)
