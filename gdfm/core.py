"""Spectral GDFM estimators, following the MATLAB reference implementation."""
from __future__ import annotations
import warnings
import numpy as np


class Result(dict):
    """Dictionary with attribute access; array fields are ordinary NumPy arrays."""
    def __setattr__(self, key, value):
        self[key] = value

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


def matrix(x):
    a = np.asarray(x)
    if a.ndim != 2 or not a.size or np.iscomplexobj(a) or not np.issubdtype(a.dtype, np.number) or not np.isfinite(a).all():
        raise ValueError('Expected a nonempty finite real T-by-n matrix.')
    return a.astype(float)


def integer(x, low, high=None, name='parameter'):
    if isinstance(x, (bool, np.bool_)) or not np.isscalar(x) or not np.isrealobj(x) or not np.isfinite(x) or int(x) != x or x < low or (high is not None and x > high):
        raise ValueError(f'Invalid integer {name}: {x}')
    return int(x)


def adj(a):
    return np.swapaxes(a.conj(), 0, 1)


def mm(a, b):
    return np.einsum('ikf,kjf->ijf', a, b)


def herm(a):
    return (a + a.conj().T)/2


def eigdesc(a):
    d, v = np.linalg.eigh(herm(a))
    return d[::-1], v[:, ::-1]


def spectral_core(X, q, m, f, cov_method='Bartlett_triang'):
    """Lag covariance uses denominator T-k; spectrum has no 1/(2*pi) factor."""
    X = matrix(X); T, n = X.shape
    q = integer(q, 1, n-1, 'q'); m = integer(m, 1, T-1, 'm'); f = integer(f, 1, name='f')
    if cov_method.lower() not in ('bartlett_triang', 'normal'):
        raise ValueError('Use Bartlett_triang or Normal.')
    G = np.zeros((n,n,2*m+1)); lags = np.arange(-m,m+1)
    for k in range(m+1):
        g = X[k:].T @ X[:T-k]/(T-k)
        if cov_method.lower() == 'bartlett_triang': g *= (m+1-k)/(m+1)
        G[:,:,m+k] = g
        if k: G[:,:,m-k] = g.T
    omega = 2*np.pi*np.arange(-f,f+1)/(2*f+1)
    S = np.zeros((n,n,len(omega)),complex); V = np.zeros((n,q,len(omega)),complex); D = np.zeros((q,len(omega)))
    C = np.zeros_like(S)
    for j in range(f+1):
        s = herm(np.einsum('abk,k->ab',G,np.exp(-1j*lags*omega[j])))
        if j == f: s = s.real
        d,v = eigdesc(s); v = v[:,:q]; d = d[:q]
        c = (v*d) @ v.conj().T
        S[:,:,j]=s; V[:,:,j]=v; D[:,j]=d; C[:,:,j]=c
        if j < f:
            S[:,:,-1-j]=s.conj(); V[:,:,-1-j]=v.conj(); D[:,-1-j]=d; C[:,:,-1-j]=c.conj()
    return Result(full=S, common=C, idio=S-C, eigvec=V, eigval=D, omega=omega, covarianceLag=G, lags=lags, window=cov_method)


def spectral_to_lag(H, omega, lags):
    return (np.einsum('ijf,kf->ijk',H,np.exp(1j*np.outer(lags,omega)))/len(omega)).real


def apply_filter(X, H, lags):
    """Matrix lag filter with zero padding; positive lags use past samples."""
    X=np.asarray(X); H=np.asarray(H); lags=np.asarray(lags)
    if X.ndim != 2 or H.ndim != 3 or H.shape[1] != X.shape[1] or lags.shape != (H.shape[2],) or not np.isfinite(lags).all() or np.any(lags != lags.astype(int)):
        raise ValueError('Incompatible filter dimensions or lags.')
    T=len(X); Y=np.zeros((T,H.shape[0]),dtype=np.result_type(X,H,float))
    for j,k in enumerate(lags.astype(int)):
        a=max(0,k); b=min(T,T+k)
        if b>a: Y[a:b] += X[a-k:b-k] @ H[:,:,j].T
    return Y


def one_sided_factors(X,S,r):
    """Estimate weighted static directions from zero-lag spectral covariance."""
    C=herm(S.common.mean(axis=2).real); G=X.T@X/len(X); Xi=herm(G-C)
    raw=np.diag(Xi); floor=1e-8*max(1,np.max(np.abs(np.diag(G))))
    w=1/np.sqrt(np.maximum(raw,floor)); d,U=eigdesc(w[:,None]*C*w[None,:])
    P=w[:,None]*U[:,:r]; gram=herm(P.T@C@P)
    if np.linalg.cond(gram)>1e10: warnings.warn('Selected common directions are ill conditioned.',RuntimeWarning)
    A=C@P@np.linalg.pinv(gram); F=X@P; common=F@A.T
    return Result(common=common,idio=X-common,factors=F,loadings=A,factorWeights=P,genEigenvalues=d[:r],commonCovariance0=C,idioCovariance0=Xi,weightsBeforeFloor=raw,weightFloor=floor,normalizationGram=gram)


def lee_dynamic(X,S,lags):
    """Phase-align dynamic eigenvectors and form finite A(L), B(L) filters."""
    A=S.eigvec.copy(); f=(A.shape[2]-1)//2
    for j in range(f+1,A.shape[2]):
        overlap=np.sum(A[:,:,j-1].conj()*A[:,:,j],axis=0)
        phase=np.where(np.abs(overlap)>1e-12,np.exp(-1j*np.angle(overlap)),1)
        A[:,:,j]*=phase; A[:,:,-1-j]=A[:,:,j].conj()
    B=adj(A); K=mm(A,B); baseline=mm(S.eigvec,adj(S.eigvec))
    HA=spectral_to_lag(A,S.omega,lags); HB=spectral_to_lag(B,S.omega,lags)
    F=apply_filter(X,HB,lags); C=apply_filter(F,HA,lags)
    return Result(factors=F,common=C,idio=X-C,loadings=HA,extraction=HB,spectralLoading=A,spectralFilter=B,spectrumCommon=mm(K,S.full),lags=lags,phaseInvarianceError=np.linalg.norm(K-baseline,axis=(0,1)).max(),timeSamples=len(X))


def factor_var(F,p=1,identify_shocks=False,estimator='OLS'):
    """Finite VAR with mean-implied intercept, OLS or biased-moment Yule-Walker."""
    F=matrix(F); T,r=F.shape; p=integer(p,1,name='p')
    if T-p<=r*p: raise ValueError('Require T-p > r*p.')
    Fc=F-F.mean(axis=0); reg=np.hstack([Fc[p-j:T-j] for j in range(1,p+1)])
    if np.linalg.matrix_rank(reg)<r*p: raise ValueError('Lagged factors are rank deficient.')
    err=np.nan
    if estimator.lower()=='ols': stack=np.linalg.lstsq(reg,Fc[p:],rcond=None)[0].T
    elif estimator.lower()=='yulewalker':
        gam=[Fc[h:].T@Fc[:T-h]/T for h in range(p+1)]
        H=np.hstack(gam[1:]); G=np.block([[gam[h-j] if h>=j else gam[j-h].T for h in range(p)] for j in range(p)])
        if np.linalg.cond(G)>1e12: raise ValueError('Yule-Walker covariance matrix nearly singular.')
        stack=np.linalg.solve(G.T,H.T).T; err=np.linalg.norm(stack@G-H)/max(1,np.linalg.norm(H))
    else: raise ValueError('Estimator must be OLS or YuleWalker.')
    M=np.stack(np.split(stack,p,axis=1),axis=2); c=(np.eye(r)-M.sum(axis=2))@F.mean(axis=0)
    fitted=np.full_like(F,np.nan); fitted[p:]=c+sum(F[p-j:T-j]@M[:,:,j-1].T for j in range(1,p+1))
    eps=F-fitted; cov=herm(eps[p:].T@eps[p:]/(T-p)); companion=np.zeros((r*p,r*p)); companion[:r]=stack
    if p>1: companion[r:,:-r]=np.eye(r*(p-1))
    radius=float(np.max(np.abs(np.linalg.eigvals(companion))))
    if radius>=1: warnings.warn(f'Estimated VAR spectral radius {radius:.3g} >= 1.',RuntimeWarning)
    Z=delta=None
    if identify_shocks:
        Z=np.linalg.cholesky(cov)
        if np.linalg.cond(Z)>1e12: raise ValueError('Innovation covariance ill-conditioned.')
        delta=np.full_like(F,np.nan); delta[p:]=np.linalg.solve(Z,eps[p:].T).T
    return Result(coefficient=M,noiseLoading=np.concatenate([np.eye(r)[:,:,None],-M],axis=2),intercept=c,innovations=eps,shockLoading=Z,whitenedShocks=delta,innovationCovariance=cov,fitted=fitted,spectralRadius=radius,varLags=p,innovationStart=p,estimator=estimator,yuleWalkerMomentError=err)


def validate_spectrum(S,omega,tolerance=1e-7):
    S=np.asarray(S); omega=np.asarray(omega)
    if S.ndim!=3 or S.shape[0]!=S.shape[1] or S.shape[2]<3 or S.shape[2]%2!=1 or not np.isfinite(S).all(): raise ValueError('Expected finite square CPSD on odd frequency grid.')
    f=(S.shape[2]-1)//2
    if omega.shape!=(2*f+1,) or not np.isfinite(omega).all() or not np.allclose(omega,2*np.pi*np.arange(-f,f+1)/(2*f+1),atol=1e-9,rtol=0): raise ValueError('Invalid centered angular-frequency grid.')
    tol=tolerance*max(1,np.linalg.norm(S))
    if np.linalg.norm(S-adj(S),axis=(0,1)).max()>tol or np.linalg.norm(S-S[:,:,::-1].conj(),axis=(0,1)).max()>tol: raise ValueError('Spectrum lacks Hermitian/conjugate symmetry.')
    return S,omega,f,tol


def frequency_spca(S,omega,X,r=None):
    """Deterministic zero-lag PCA projection; not a stochastic CPSD sampler."""
    S,omega,f,tol=validate_spectrum(S,omega); X=matrix(X); n=S.shape[0]
    if X.shape[1]!=n: raise ValueError('Spectrum and observations have different dimensions.')
    r=integer(n if r is None else r,1,n,'static factors')
    phi=np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(S,axes=2),axis=2),axes=2)
    if np.max(np.abs(phi.imag))>tol: raise ValueError('Complex covariance after IFFT.')
    phi=phi.real; C=herm(phi[:,:,f]); d,Q=eigdesc(C); etol=1e-9*max(1,np.linalg.norm(C,2))
    if d[-1]<-etol: raise ValueError('Zero-lag covariance not positive semidefinite.')
    P=Q[:,:r]; proj=P@P.T; Y=X@proj; resid=X-Y
    return Result(covarianceLags=phi,lags=np.arange(-f,f+1),covariance0=C,eigenvectors=Q,eigenvalues=d,retainedEigenvectors=P,staticScores=X@P,projection=proj,projectedStandardized=Y,residualStandardized=resid,relativeProjectionError=np.linalg.norm(resid)/max(np.linalg.norm(X),np.finfo(float).eps),inverseFormValid=bool(np.all(d[:r]>etol)),staticFactors=r)


def extract(X,method='TwoSided',q=None,r=None,m=None,f=None,cov_method='Bartlett_triang',var_lags=1,standardize=True,static_factors=None):
    """Fit GDFM to a T-by-n matrix; see README for method-specific fields.

    Estimation is offline. Two-sided filters use leads as well as lags.
    Frequency has no time-domain common path; its SPCA result is separate.
    """
    X=matrix(X); T,n=X.shape
    if T<12 or n<3: raise ValueError('Require at least 12 observations and 3 series.')
    aliases={'twosided':'TwoSided','onesided':'OneSided','lee':'Lee','frequency':'Frequency','frequencydomain':'Frequency'}
    method=aliases.get(str(method).lower().replace('-',''))
    if method is None: raise ValueError('Unknown GDFM method.')
    q=integer(min(2,n-1) if q is None else q,1,n-1,'q'); r=integer(q if r is None else r,1,n-1,'r')
    m=integer(int(np.sqrt(T)) if m is None else m,1,T-1,'m'); f=integer(m if f is None else f,1,name='f'); p=integer(var_lags,1,name='var_lags')
    if static_factors is not None and method!='Frequency': raise ValueError('static_factors applies only to Frequency.')
    rs=integer(n if static_factors is None else static_factors,1,n,'static_factors')
    if method=='Frequency' and 2*f+1<=m: raise ValueError('Require 2*f+1 > m for zero-lag SPCA.')
    if method=='Lee' and r!=q: raise ValueError('Lee requires r == q.')
    if method in ('Lee','OneSided') and T-p<=r*p: raise ValueError('VAR order too large.')
    sd=X.std(axis=0,ddof=1)
    if np.any(sd<=0): raise ValueError('Constant series are not supported.')
    mu=X.mean(axis=0); scale=sd if standardize else np.ones(n); Z=(X-mu)/scale
    S=spectral_core(Z,q,m,f,cov_method); A=S.eigvec; B=adj(A); F=mm(B,S.full); C=mm(A,F); K=mm(A,B); lags=np.arange(-m,m+1)
    R=Result({k:None for k in ('factors','loadings','shocks','dynamicShocks','whiteNoise','shockLoading','noiseLoading','innovations','var','common','idiosyncratic','commonWithMean','idiosyncraticOriginal','reconstruction','frequencyTimeSeries')})
    R.update(method=method,input=X,standardized=Z,mean=mu,scale=scale,spectral=S,factorSpectrum=F,filters=Result(frequencyExtraction=B,frequencyLoading=A,frequencyProjector=K,lags=lags),settings=Result(q=q,r=r,m=m,f=f,VARLags=p,CovMethod=cov_method,Standardize=standardize,StaticFactors=rs))
    if method=='TwoSided':
        H=spectral_to_lag(K,S.omega,lags); HB=spectral_to_lag(B,S.omega,lags); HA=spectral_to_lag(A,S.omega,lags)
        R.update(common=apply_filter(Z,H,lags),factors=apply_filter(Z,HB,lags),loadings=A,identification='Finite two-sided spectral projection; factor coordinates depend on eigenvector phase and rotation.')
        R.filters.update(common=H,factorExtraction=HB,factorLoading=HA)
    elif method=='Frequency':
        R.update(factors=F,loadings=A,identification='Matrix-valued spectral factors, not time-domain trajectories.')
        R.filters.dynamic=B; R.spectral.update(common=C,idio=S.full-C)
        H=frequency_spca(S.full,S.omega,Z,rs); H.update(method='ZeroLagSPCA',projectedOriginal=H.projectedStandardized*scale+mu,residualOriginal=H.residualStandardized*scale); H['reconstructedOriginal']=H.projectedOriginal+H.residualOriginal; R['frequencyTimeSeries']=H
    else:
        O=one_sided_factors(Z,S,r) if method=='OneSided' else lee_dynamic(Z,S,lags)
        R.update(common=O.common,factors=O.factors,loadings=O.loadings)
        if method=='OneSided':
            R['static']=O; R.filters.update(staticExtraction=O.factorWeights,staticLoading=O.loadings); R['identification']='Contemporaneous static factors; not the full Forni forecasting algorithm.'
        else:
            R['lee']=O; R.filters.update(factorExtraction=O.extraction,factorLoading=O.loadings,frequencyExtraction=O.spectralFilter,frequencyLoading=O.spectralLoading,dynamic=O.spectralFilter); R.spectral.update(common=O.spectrumCommon,idio=S.full-O.spectrumCommon); R['identification']='Finite dynamic filters, Yule-Walker VAR and Cholesky-normalized innovations; not uniquely identified structural shocks.'
        V=factor_var(O.factors,p,method=='Lee','YuleWalker' if method=='Lee' else 'OLS'); R.update(var=V,innovations=V.innovations,noiseLoading=V.noiseLoading)
        if method=='Lee': R.update(shocks=V.whitenedShocks,dynamicShocks=V.whitenedShocks,whiteNoise=V.whitenedShocks,shockLoading=V.shockLoading)
    D=Result(commonFitScore=np.nan,maxReconstructionError=np.nan,maxSpectralIdentityError=np.max(np.abs(C-mm(A*S.eigval[None,:,:],B))))
    if R.common is not None:
        R['idiosyncratic']=Z-R.common; R['commonWithMean']=R.common*scale+mu; R['idiosyncraticOriginal']=R.idiosyncratic*scale; R['reconstruction']=R.commonWithMean+R.idiosyncraticOriginal
        D.update(commonFitScore=1-np.sum(R.idiosyncratic**2)/np.sum(Z**2),maxReconstructionError=np.max(np.abs(R.reconstruction-X)))
    if method=='Frequency': D.update(staticProjectionError=H.relativeProjectionError,maxStaticDecompositionError=np.max(np.abs(H.reconstructedOriginal-X)))
    if R.var is not None:
        D.update(varSpectralRadius=V.spectralRadius,innovationStart=p,varEstimation=V.estimator,yuleWalkerMomentError=V.yuleWalkerMomentError)
        if method=='Lee': D.update(leePhaseProjectionError=O.phaseInvarianceError,maxShockReconstructionError=np.max(np.abs(R.shocks[p:]@R.shockLoading.T-R.innovations[p:])))
    R['diagnostics']=D
    return R


def select_q(X,q_max=None,m=None,f=40,plot=False):
    """Exploratory mean dynamic-eigenvalue gap heuristic, not a formal selector."""
    X=matrix(X); T,n=X.shape
    if T<20 or n<4 or np.any(X.std(axis=0)==0): raise ValueError('Require T>=20, n>=4, no constant columns.')
    q_max=integer(min(5,n-2) if q_max is None else q_max,1,n-2,'q_max'); m=min(16,int(np.sqrt(T))) if m is None else m
    S=spectral_core((X-X.mean(0))/X.std(0,ddof=1),n-1,m,f); lam=np.maximum(S.eigval,0).mean(axis=1); floor=1e-12*max(1,lam.max()); ratios=lam[:q_max]/np.maximum(lam[1:q_max+1],floor); q=int(np.argmax(ratios)+1)
    info=Result(eigenvalues=lam,ratios=ratios,candidates=np.arange(1,q_max+1),recommendedQ=q,settings=Result(m=m,f=f,QMax=q_max),methodDescription='Largest adjacent mean dynamic-eigenvalue ratio; heuristic only')
    if plot:
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(1,2,figsize=(9,3)); ax[0].semilogy(np.arange(1,len(lam)+1),np.maximum(lam,floor),'o-'); ax[0].set(title='Mean dynamic eigenspectrum',xlabel='Eigenvalue index'); ax[1].plot(info.candidates,ratios,'o-'); ax[1].axvline(q,ls='--'); ax[1].set(title=f'Spectral gap: q={q}',xlabel='Candidate q'); fig.tight_layout()
    return q,info
