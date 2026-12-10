"""Downstream scenario utilities; separate from GDFM estimation."""
import numpy as np
from .core import Result, matrix, integer, herm, validate_spectrum


def residual_bootstrap(residual,block_length=24,n_scenarios=5,rng=None):
    residual=matrix(residual); T,n=residual.shape; b=integer(block_length,1,T,'block_length'); N=integer(n_scenarios,1,name='n_scenarios'); rng=np.random.default_rng(rng)
    pool=residual-residual.mean(0); out=np.empty((T,n,N))
    for s in range(N):
        idx=(rng.integers(T,size=(int(np.ceil(T/b)),1))+np.arange(b))%T
        out[:,:,s]=pool[idx.ravel()[:T]]
    return out


def simulate_var(V,innovations,initial_factors):
    E=matrix(innovations); initial=matrix(initial_factors); T,r=E.shape; p=V.varLags
    if initial.shape!=(p,r) or V.coefficient.shape!=(r,r,p) or T<=p or V.spectralRadius>=1: raise ValueError('Invalid dimensions or unstable VAR.')
    F=np.empty_like(E); F[:p]=initial
    for t in range(p,T): F[t]=V.intercept+E[t]+sum(V.coefficient[:,:,j]@F[t-j-1] for j in range(p))
    return F


def prepare_psd_spectrum(S,omega):
    """Project each CPSD onto the PSD cone; return maximum relative correction."""
    S,omega,f,_=validate_spectrum(S,omega); out=np.empty_like(S,dtype=complex); error=0.
    for j in range(f+1):
        M=herm(S[:,:,j]); M=M.real if j==f else M
        d,v=np.linalg.eigh(M); C=herm((v*np.maximum(d,0))@v.conj().T)
        error=max(error,np.linalg.norm(C-M)/max(1,np.linalg.norm(M))); out[:,:,j]=C
        if j<f: out[:,:,-1-j]=C.conj()
    return out,error


def spectral_synthesis(S,omega,T,n_scenarios=30,rng=None):
    """Gaussian Fourier synthesis with expected interpolated finite-grid CPSD.

    Uses real DC/Nyquist bins and conjugate symmetry; even T is required.
    Material negative eigenvalues are rejected, not silently corrected.
    """
    S,omega,f,_=validate_spectrum(S,omega,1e-8); T=integer(T,4,name='T'); N=integer(n_scenarios,1,name='n_scenarios')
    if T%2: raise ValueError('T must be even.')
    rng=np.random.default_rng(rng); n=S.shape[0]; bins=T//2+1; root=np.empty((bins,n,n),complex); target=np.zeros((n,n)); wpos=omega[f:]
    for k,w in enumerate(2*np.pi*np.arange(bins)/T):
        w=min(w,wpos[-1]); hi=int(np.searchsorted(wpos,w)); hi=min(hi,len(wpos)-1)
        if hi==0: M=S[:,:,f]
        else:
            a=(w-wpos[hi-1])/(wpos[hi]-wpos[hi-1]); M=(1-a)*S[:,:,f+hi-1]+a*S[:,:,f+hi]
        M=herm(M); endpoint=k in (0,bins-1)
        if endpoint: M=M.real
        d,v=np.linalg.eigh(M)
        if d.min() < -1e-7*max(1,np.linalg.norm(M,2)): raise ValueError('Target spectrum has a negative eigenvalue; prepare PSD spectrum first.')
        root[k]=v*np.sqrt(np.maximum(d,0)); target+=(1 if endpoint else 2)*(root[k]@root[k].conj().T).real/T
    out=np.empty((T,n,N)); mean_cov=np.zeros_like(target)
    for s in range(N):
        z=(rng.normal(size=(bins,n))+1j*rng.normal(size=(bins,n)))/np.sqrt(2); z[0]=rng.normal(size=n); z[-1]=rng.normal(size=n)
        coeff=np.sqrt(T)*np.einsum('kij,kj->ki',root,z); path=np.fft.irfft(coeff,n=T,axis=0); out[:,:,s]=path; mean_cov+=path.T@path/(T*N)
    return out,Result(targetCovariance=target,meanEmpiricalCovariance=mean_cov,relativeEnsembleCovarianceError=np.linalg.norm(mean_cov-target)/max(np.linalg.norm(target),np.finfo(float).eps),frequencyBins=bins)


def scenario_diagnostics(reference,scenarios):
    X=matrix(reference); Y=np.asarray(scenarios)
    if Y.ndim==2: Y=Y[:,:,None]
    if Y.ndim!=3 or Y.shape[:2]!=X.shape or not np.isfinite(Y).all(): raise ValueError('Scenario dimensions or values invalid.')
    def cov(a):
        z=a-a.mean(0); return z.T@z/len(a)
    def lag(a):
        u=a[:-1]-a[:-1].mean(0); v=a[1:]-a[1:].mean(0); return (u*v).sum(0)/np.maximum(np.sqrt((u*u).sum(0)*(v*v).sum(0)),np.finfo(float).eps)
    C=cov(X); L=lag(X); den=max(np.linalg.norm(C),np.finfo(float).eps)
    return Result(covarianceRelativeError=np.array([np.linalg.norm(cov(y)-C)/den for y in Y.transpose(2,0,1)]),meanAbsLag1CorrelationError=np.array([np.mean(np.abs(lag(y)-L)) for y in Y.transpose(2,0,1)]),referenceLag1Correlation=L)
