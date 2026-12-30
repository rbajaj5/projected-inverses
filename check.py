"""Dense-matrix cross-check and convergence tests for b integration."""
from simulate import *
from scipy.special import ellipk
from scipy.stats import beta as beta_law
from scipy.stats import kstest
def tests():
    rng=np.random.default_rng(73019)
    for beta in [1,2]:
        n=64
        a=np.load(ROOT/f'draws_{n}_{beta}.npz')
        ks=a['ks']
        data=a['draws']
        # A direct check of both formula and sampling with dense matrices.
        samples=[]
        maxerr=0
        for _ in range(1200):
            h=normal(rng,(n,n),beta)
            H=(h+h.conj().T)/np.sqrt(2*n)
            t,U=np.linalg.eigh(H)
            b=normal(rng,n,beta)
            b/=np.linalg.norm(b)
            inv=np.linalg.inv(H)
            norm=np.linalg.norm(inv,2)
            x=inv@b
            row=[]
            for k in [1,4,16]:
                s=np.linalg.svd(inv[:k],compute_uv=False)
                r=s[0]/norm
                p=np.linalg.norm(x[:k])/np.linalg.norm(x)
                d=np.min(abs(t))/t
                r2=np.linalg.norm(U[:k]*d,2)
                assert abs(r-r2)<2e-10
                w=(s/s[0])**2
                val=conditional_vector(w,beta,n)
                if np.isfinite(val):
                    maxerr=max(maxerr,abs(val-conditional_vector(w,beta,n,.125)))
                row.append([r,p,r/p])
            samples.append(row)
        dense=np.array(samples)
        print('beta',beta,'max quadrature drift',maxerr)
        assert maxerr<1e-8
        for j,k in enumerate([1,4,16]):
            v=data[:,list(ks).index(k),:3]
            z=(dense[:,j,0].mean()-v[:,0].mean())/np.sqrt(v[:,0].var()/len(v)+dense[:,j,0].var()/len(dense))
            ks_dist=kstest(v[:,1]**2,beta_law(beta*k/2,beta*(n-k)/2).cdf).statistic
            print('   k',k,'dense vs spectral mean difference in SE',round(z,3),'squared projection KS',round(ks_dist,4))
            assert abs(z)<5 and ks_dist<.04
        # Real rank 2 has a closed angular integral expressed via K.
        if beta==1:
            for a2 in [1,0.5,0.01,1e-4,1e-6]:
                exact=2*np.exp(gammaln(n/2)-gammaln((n-1)/2))*ellipk(1-a2)/np.sqrt(n*np.pi)
                assert abs(conditional_vector(np.array([1,a2]),beta,n)-exact)<1e-8
        for n,_ in SETTINGS:
            a=np.load(ROOT/f'draws_{n}_{beta}.npz')
            q=a['draws']
            assert np.allclose(q[:,-1,0:3],1)
            assert np.all(np.diff(q[:,:,0],axis=1)>=-1e-12)
            assert np.all(np.diff(q[:,:,1],axis=1)>=-1e-12)
            assert np.allclose(q[:,:,2]*q[:,:,5],q[:,:,7])
            assert np.allclose(q[:,:,3]*q[:,:,8],q[:,:,7])
            assert np.allclose(q[:,:,6],q[:,0:1,6])
            assert np.isfinite(q[:,:,[0,1,2,3,5,6,7,8]]).all()
            assert np.isfinite(q[:,1:,4]).all()
            if beta==1: assert np.isinf(q[:,0,4]).all()
            if beta==2: assert np.isfinite(q[:,0,4]).all()
    print("PASS")
if __name__=='__main__':
    tests()
