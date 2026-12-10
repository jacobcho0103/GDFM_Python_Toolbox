"""Numerical, reconstruction, published-equation and workflow checks."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from gdfm import (extract, select_q, apply_filter, factor_var, spectral_core,
                  frequency_spca, simulate_var, spectral_synthesis, prepare_psd_spectrum,
                  residual_bootstrap, preprocess_seasonality, restore_seasonality)
from gdfm.demos import demo_data, run_all_examples

METHODS=('TwoSided','OneSided','Lee','Frequency')

@pytest.fixture(scope='module')
def data(): return demo_data()

@pytest.mark.parametrize('method',METHODS)
def test_extraction(data,method):
    X,truth=data; R=extract(X,method,q=2,m=16,f=40,var_lags=2); Z=R.standardized; S=R.spectral
    assert S.full.shape==(12,12,81)
    assert_allclose(S.full,S.common+S.idio,atol=1e-10)
    assert_allclose(S.full,S.full.swapaxes(0,1).conj(),atol=1e-10)
    assert_allclose(S.full,S.full[:,:,::-1].conj(),atol=1e-10)
    assert R.diagnostics.maxSpectralIdentityError<1e-9
    if method=='Frequency':
        assert R.common is None and R.factors.shape==(2,12,81)
        H=R.frequencyTimeSeries; assert_allclose(H.covariance0,Z.T@Z/len(Z),atol=1e-10); assert_allclose(H.projectedOriginal,X,atol=1e-10)
        for j in range(81):
            A=R.loadings[:,:,j]; B=R.filters.dynamic[:,:,j]; F=R.factors[:,:,j]
            assert_allclose(B,A.conj().T,atol=1e-12); assert_allclose(B@A,np.eye(2),atol=1e-12)
            assert_allclose(F,B@S.full[:,:,j],atol=1e-10); assert_allclose(S.common[:,:,j],A@F,atol=1e-10)
    else:
        assert R.common.shape==X.shape; assert_allclose(R.common+R.idiosyncratic,Z,atol=1e-12); assert_allclose(R.reconstruction,X,atol=1e-12)
        assert np.linalg.norm((R.common*R.scale-truth.common)[32:-32])<np.linalg.norm(truth.idiosyncratic[32:-32])
    if method=='TwoSided':
        K=R.filters.common; assert_allclose(K,K.swapaxes(0,1)[:,:,::-1],atol=1e-10); assert_allclose(R.common,apply_filter(Z,K,R.filters.lags))
    if method=='OneSided':
        assert_allclose(R.factors,Z@R.filters.staticExtraction); assert_allclose(R.common,R.factors@R.loadings.T); assert R.shocks is None
    if method=='Lee':
        p=R.var.varLags; d=R.shocks[p:]; assert_allclose(R.factors,apply_filter(Z,R.filters.factorExtraction,R.filters.lags)); assert_allclose(R.common,apply_filter(R.factors,R.loadings,R.filters.lags)); assert_allclose(d@R.shockLoading.T,R.innovations[p:],atol=1e-12); assert_allclose(d.T@d/len(d),np.eye(2),atol=1e-12); assert R.var.yuleWalkerMomentError<1e-10; assert R.lee.phaseInvarianceError<1e-10
        assert np.isnan(R.shocks[:p]).all(); assert np.isnan(R.innovations[:p]).all()


def test_spectrum_direct_reference(data):
    # Independent literal summation of lag covariances and spectral projection.
    X=data[0][:100,:4]; Z=(X-X.mean(0))/X.std(0,ddof=1); m,f=5,9; S=spectral_core(Z,2,m,f)
    for k,w in enumerate(S.omega):
        ref=Z.T@Z/len(Z)
        ref=ref.astype(complex)
        for h in range(1,m+1):
            G=Z[h:].T@Z[:-h]/(len(Z)-h)*(m+1-h)/(m+1)
            ref+=G*np.exp(-1j*h*w)+G.T*np.exp(1j*h*w)
        assert_allclose(S.full[:,:,k],ref,atol=1e-11)
    # Both directions and boundary conventions, non-conjugating row product.
    X=np.arange(1,6.)[:,None]; H=np.array([[[2.,3.,4.]]]); lags=np.array([-1,0,1]); expected=np.array([3*X[t,0]+(2*X[t+1,0] if t+1<len(X) else 0)+(4*X[t-1,0] if t>0 else 0) for t in range(len(X))])
    assert_allclose(apply_filter(X,H,lags)[:,0],expected)


def test_spca_interventions(data):
    X=data[0]; R=extract(X,'Frequency',q=2,m=16,f=40,static_factors=2); S=R.spectral; H=R.frequencyTimeSeries
    assert H.relativeProjectionError>0.01
    n=X.shape[1]; P=H.eigenvectors; d=H.eigenvalues
    # Add positive rank-one covariance in a new direction to rotate the retained space.
    v=(P[:,0]+P[:,2])/np.sqrt(2); alt=S.full+2*np.outer(v,v)[:,:,None]; h=frequency_spca(alt,S.omega,R.standardized,2)
    assert np.linalg.norm(h.projectedStandardized-H.projectedStandardized)>1e-3
    assert_allclose(frequency_spca(alt,S.omega,R.standardized,n).projectedStandardized,R.standardized,atol=1e-10)
    shift=S.full+2*np.eye(n)[:,:,None]; assert_allclose(frequency_spca(shift,S.omega,R.standardized,2).projection,H.projection,atol=1e-10)
    Rfull=extract(X,'Frequency',q=2,m=16,f=40); assert_allclose(Rfull.spectral.common,R.spectral.common,atol=1e-10)


def test_known_var():
    rng=np.random.default_rng(71); M=np.stack([[[.45,.12],[-.08,.35]],[[-.15,.02],[.03,.12]]],axis=2); c=np.array([.15,-.1]); T=12000; e=rng.normal(size=(T,2)); F=np.zeros((T,2))
    for t in range(2,T): F[t]=c+M[:,:,0]@F[t-1]+M[:,:,1]@F[t-2]+e[t]
    F=F[500:]; V=factor_var(F,2,True,'YuleWalker'); assert np.linalg.norm(V.coefficient-M)/np.linalg.norm(M)<.12; assert np.linalg.norm(V.intercept-c)<.06; assert V.spectralRadius<1; assert V.yuleWalkerMomentError<1e-10
    eps=V.innovations.copy(); eps[:2]=0; assert_allclose(simulate_var(V,eps,F[:2]),F,atol=1e-12)


def oracle_data(T,noise,seed):
    # Same data-generating model as MATLAB GDFM_StressTest.
    rng=np.random.default_rng(seed); n=10; a=np.array([.68,-.38]); angles=np.linspace(0,2*np.pi,n)
    A0=np.column_stack([np.linspace(.8,1.25,n),.75*np.cos(angles)])
    A1=np.column_stack([.20*np.sin(angles),.14*np.cos(angles+.3)])
    u=rng.normal(size=(T+300,2)); F=np.zeros_like(u)
    for t in range(1,len(F)): F[t]=a*F[t-1]+u[t]
    truth=(F@A0.T+np.vstack([np.zeros((1,2)),F[:-1]])@A1.T)[300:]
    return truth+noise*rng.normal(size=truth.shape),truth,a,A0,A1


@pytest.mark.parametrize('T',[800,1600])
@pytest.mark.parametrize('noise',[.25,.5])
@pytest.mark.parametrize('seed',[11,23,47])
def test_stress(T,noise,seed):
    X,truth,a,A0,A1=oracle_data(T,noise,seed+10000*(1+(T==1600))+100*(1+(noise==.5)))
    for method in METHODS:
        R=extract(X,method,q=2,m=18,f=25,var_lags=2)
        assert np.isfinite(R.spectral.full).all(); assert_allclose(R.spectral.full,R.spectral.common+R.spectral.idio,atol=1e-9)
        assert_allclose(R.spectral.full,R.spectral.full[:,:,::-1].conj(),atol=1e-9)
        if method=='Frequency':
            assert_allclose(R.frequencyTimeSeries.projectedOriginal,X,atol=1e-10)
            oracle=[]
            for w in R.spectral.omega:
                H=A0+A1*np.exp(-1j*w); d=1/np.abs(1-a*np.exp(-1j*w))**2
                oracle.append(((H*d)@H.conj().T)/R.scale[:,None]/R.scale[None,:])
            oracle=np.stack(oracle,axis=2)
            error=np.linalg.norm(R.spectral.common-oracle)/np.linalg.norm(oracle)
            assert np.isfinite(error)
            print(f'Oracle relative spectral error: {error:.4f}')
        else:
            assert_allclose(R.reconstruction,X,atol=1e-10)
            assert np.linalg.norm(R.commonWithMean-truth)<np.linalg.norm(X-truth)


@pytest.mark.parametrize('T',[800,1600])
def test_additional_ar2_recovery_diagnostic(T):
    # The demo AR(2) generator is distinct from the AR(1) oracle stress model.
    # Recovery is diagnostic, not a universal guarantee for arbitrary data.
    X,truth=demo_data(T=T,noise_std=.25,seed=37)
    for method in METHODS[:3]:
        R=extract(X,method,q=2,m=14,f=22,var_lags=2)
        assert_allclose(R.reconstruction,X,atol=1e-10)
        ratio=np.linalg.norm(R.commonWithMean-truth.common-truth.mean)/np.linalg.norm(truth.idiosyncratic)
        assert np.isfinite(ratio)
        print(f'Additional AR(2) stress: T={T}, {method}, recovery/noise={ratio:.4f}')


def test_sampler_and_bootstrap():
    # Analytic white spectrum: covariance independent of frequency.
    C=np.array([[2.,.4],[.4,1.]]); w=2*np.pi*np.arange(-10,11)/21; S=np.repeat(C[:,:,None],21,axis=2); Y,info=spectral_synthesis(S,w,256,200,123)
    assert Y.shape==(256,2,200); assert_allclose(info.targetCovariance,C,atol=1e-12); assert info.relativeEnsembleCovarianceError<.04
    a=np.arange(24.)[:,None]; residual=np.hstack([a,2*a]); Y=residual_bootstrap(residual,5,3,1); assert_allclose(Y[:,1,:],2*Y[:,0,:]); assert_allclose(Y,residual_bootstrap(residual,5,3,1))
    bad=S-3*np.eye(2)[:,:,None]
    with pytest.raises(ValueError): spectral_synthesis(bad,w,256,2,1)
    fixed,_=prepare_psd_spectrum(bad,w); assert min(np.linalg.eigvalsh(fixed[:,:,j]).min() for j in range(len(w)))>=-1e-12


def test_seasonal():
    t=np.arange(720); X=np.column_stack([2+np.sin(2*np.pi*t/24)+.3*np.cos(2*np.pi*t/168)+.001*t,3+2*np.cos(2*np.pi*t/24)])
    for periods in (24,[24,168]):
        for trend in (False,True):
            Y,p=preprocess_seasonality(X,periods,trend); assert_allclose(restore_seasonality(Y,p),X,atol=1e-12); assert_allclose(restore_seasonality(np.repeat(Y[:,:,None],3,axis=2),p),np.repeat(X[:,:,None],3,axis=2),atol=1e-12); assert p.seasonalByPeriod.shape[-1]==len(np.atleast_1d(periods)); assert_allclose(p.trend+p.seasonal+p.remainder,X,atol=1e-10)
    with pytest.raises(ValueError): preprocess_seasonality(X,[24,300])


def test_demo_suite(data):
    assert select_q(data[0],m=16,f=40)[0]==2
    R=run_all_examples(True,False)
    for method,r in R.items(): assert r.scenarios.shape==(960,12,30 if method=='Frequency' else 5) and np.isfinite(r.scenarios).all()
    assert R.TwoSided.exampleSensitivity.relativeCommonChange>1e-3
    assert R.OneSided.exampleSensitivity.relativeCommonChange>1e-3
    assert R.Lee.exampleSensitivity.recursionError<1e-10
    assert np.linalg.norm(R.Lee.exampleSensitivity.commonImpulseEffect)>1e-3
    assert R.Frequency.exampleSensitivity.fullRankChange<1e-10
    assert R.Frequency.exampleSensitivity.relativeReducedChange>1e-5
    assert R.Frequency.exampleSensitivity.synthesis.relativeEnsembleCovarianceError<.1
    assert R.Seasonality.restorationError<1e-12


def test_invalid_inputs(data):
    X=data[0]
    for kwargs in ({'q':0},{'r':12},{'method':'bad'},{'method':'Lee','q':2,'r':3},{'method':'Frequency','m':20,'f':3},{'static_factors':2}):
        with pytest.raises(ValueError): extract(X,**kwargs)
    with pytest.raises(ValueError): extract(np.ones((50,3)))
    with pytest.raises(ValueError): extract(X.astype(complex)+1j)
