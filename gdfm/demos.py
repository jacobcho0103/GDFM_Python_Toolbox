"""Reproducible demonstrations corresponding to the MATLAB example suite."""
import numpy as np
from . import (Result, extract, select_q, frequency_spca, prepare_psd_spectrum,
               spectral_synthesis, residual_bootstrap, simulate_var, apply_filter,
               scenario_diagnostics, preprocess_seasonality, restore_seasonality)


def demo_data(T=960,n=12,seed=2026,noise_std=.25):
    if T<100 or n<6 or noise_std<=0: raise ValueError('Require T>=100, n>=6 and positive noise_std.')
    rng=np.random.default_rng(seed); u=rng.normal(size=(T,2)); F=np.zeros((T,2))
    for t in range(2,T): F[t]=np.array([.76,-.42])*F[t-1]+np.array([-.10,.18])*F[t-2]+u[t]
    i=2*np.pi*np.arange(1,n+1)/n; A0=np.column_stack([.95+.24*np.sin(i),.95*np.cos(i)]); A1=np.column_stack([.22+.08*np.cos(i),.18*np.sin(i)])
    chi=F@A0.T; chi[1:]+=F[:-1]@A1.T; xi=np.zeros((T,n)); noise=noise_std*rng.normal(size=(T,n))
    for t in range(1,T): xi[t]=.25*xi[t-1]+noise[t]
    mu=1+.3*np.cos(i)
    return chi+xi+mu,Result(common=chi,idiosyncratic=xi,factors=F,factorInnovations=u,loading0=A0,loading1=A1,mean=mu,q=2,T=T,n=n)


def example(method='TwoSided',plot=True):
    X,truth=demo_data(); T,n=X.shape; q,screen=select_q(X,m=16,f=40,plot=False); R=extract(X,method,q=q,m=16,f=40,var_lags=2); R['truth']=truth; R['screening']=screen
    rng=np.random.default_rng({'TwoSided':4201,'OneSided':4202,'Lee':4203,'Frequency':4204}[R.method]); N=30 if R.method=='Frequency' else 5
    if R.method=='Frequency':
        H=frequency_spca(R.spectral.full,R.spectral.omega,R.standardized,q); w=R.spectral.omega; gain=1+1.5*np.exp(-.5*((np.abs(w)-.8)/.35)**2)
        S,correction=prepare_psd_spectrum(R.spectral.idio+R.spectral.common*gain,w); Hr=frequency_spca(S,w,R.standardized,q); Hf=frequency_spca(S,w,R.standardized,n)
        Y,info=spectral_synthesis(S,w,T,N,rng); scenarios=Y*R.scale[None,:,None]+R.mean[None,:,None]
        sens=Result(modifiedSpectrum=S,frequencyGain=gain,baselineSPCA=H,modifiedSPCA=Hr,modifiedFullSPCA=Hf,relativeReducedChange=np.linalg.norm(Hr.projectedStandardized-H.projectedStandardized)/np.linalg.norm(R.standardized),fullRankChange=np.linalg.norm(Hf.projectedStandardized-R.standardized)/np.linalg.norm(R.standardized),maxPSDAdjustment=correction,synthesis=info)
        print(f'[Frequency] q={q}; full SPCA error={R.frequencyTimeSeries.relativeProjectionError:.3g}; ensemble covariance error={info.relativeEnsembleCovarianceError:.4f}')
    else:
        xi=residual_bootstrap(R.idiosyncratic,24,N,rng); scenarios=np.empty((T,n,N))
        if R.method=='TwoSided':
            alt=extract(X,'TwoSided',q=min(n-1,q+1),m=16,f=40); sens=Result(qAlternative=alt.settings.q,commonAlternative=alt.commonWithMean,filterAlternative=alt.filters.common,relativeCommonChange=np.linalg.norm(alt.common-R.common)/np.linalg.norm(R.common)); scenarios=(R.common[:,:,None]+xi)*R.scale[None,:,None]+R.mean[None,:,None]
        else:
            V=R.var; p=V.varLags; fs=np.empty((T,R.factors.shape[1],N))
            if R.method=='OneSided':
                fmod=R.factors.copy(); fmod[:,0]*=1.3; changed=fmod@R.loadings.T; sens=Result(factorsModified=fmod,commonModified=changed*R.scale+R.mean,relativeCommonChange=np.linalg.norm(changed-R.common)/np.linalg.norm(R.common))
            else:
                eps=R.innovations.copy(); eps[:p]=0; t=79; mod=eps.copy(); mod[t]+=3*R.shockLoading[:,0]; fb=simulate_var(V,eps,R.factors[:p]); fm=simulate_var(V,mod,R.factors[:p]); eff=apply_filter(fm-fb,R.loadings,R.filters.lags); sens=Result(shockIndex=0,shockTime=t,shockMagnitude=3.,factorsPerturbed=fm,commonImpulseEffect=eff,recursionError=np.linalg.norm(fb-R.factors)/np.linalg.norm(R.factors))
            for s in range(N):
                E=np.zeros_like(R.factors)
                if R.method=='OneSided': E[p:]=R.innovations[rng.integers(p,T,size=T-p)]
                else: E[p:]=rng.normal(size=(T-p,R.settings.q))@R.shockLoading.T
                fs[:,:,s]=simulate_var(V,E,R.factors[:p]); C=fs[:,:,s]@R.loadings.T if R.method=='OneSided' else apply_filter(fs[:,:,s],R.loadings,R.filters.lags); scenarios[:,:,s]=(C+xi[:,:,s])*R.scale+R.mean
            sens['factorScenarios']=fs
        error=np.linalg.norm((R.common*R.scale-truth.common)[16:-16])/np.linalg.norm(truth.common[16:-16]); print(f'[{R.method}] q={q}; interior common recovery error={error:.4f}')
    R['exampleSensitivity']=sens
    R['scenarios']=scenarios
    R['scenarioDiagnostics']=scenario_diagnostics(X,scenarios)
    # Retain the MATLAB example field names as aliases.
    R['exampleScenarios']=scenarios
    R['exampleScenarioStats']=R.scenarioDiagnostics
    if R.method in ('OneSided','Lee'):
        R['exampleScenarioFactors']=sens.factorScenarios
    if R.method=='TwoSided':
        sens['parameter']='Dynamic eigenvector count q'
    elif R.method=='OneSided':
        sens.update(factorGain=1.30,factorIntervention=sens.factorsModified,
                    intervenedObservations=sens.commonModified+R.idiosyncraticOriginal)
    elif R.method=='Lee':
        sens['factorRecursionError']=sens.recursionError
    else:
        sens.update(relativeReducedProjectionChange=sens.relativeReducedChange,
                    relativeFullRankProjectionError=sens.fullRankChange)
        R['exampleSpectralSynthesis']=sens.synthesis
    print(f'  {N} scenarios; mean covariance error={R.scenarioDiagnostics.covarianceRelativeError.mean():.4f}; lag-1 error={R.scenarioDiagnostics.meanAbsLag1CorrelationError.mean():.4f}')
    if plot: plot_example(R)
    return R


def plot_example(R):
    import matplotlib.pyplot as plt
    X=R.input; ix=slice(0,250); S=R.spectral; k=R.settings.f; sens=R.exampleSensitivity
    fig,ax=plt.subplots(2,3,figsize=(13,7)); fig.suptitle(f'{R.method}: decomposition and extracted quantities')
    ax[0,0].plot(X[ix,0],label='Observed',color='k')
    if R.common is not None:
        ax[0,0].plot(R.commonWithMean[ix,0],label='Estimated common'); ax[0,1].plot(R.idiosyncratic[ix,0]); ax[0,1].set_title('Standardized residual'); ax[0,2].plot(R.factors[ix]); ax[0,2].set_title('Factor paths'); A=R.loadings if R.loadings.ndim==2 else R.loadings[:,:,R.settings.m if R.method=='Lee' else k]
        ax[1,1].imshow(np.abs(A),aspect='auto'); ax[1,1].set_title('Loading magnitude')
        if R.method=='TwoSided': ax[1,2].plot(R.filters.lags,R.filters.common[0,0]); ax[1,2].set_title('K(L), first diagonal')
        elif R.method=='Lee': ax[1,2].plot(R.shocks[ix,0]); ax[1,2].set_title('Cholesky-normalized shock')
        else: ax[1,2].bar(np.arange(len(R.static.genEigenvalues)),R.static.genEigenvalues); ax[1,2].set_title('Selected generalized eigenvalues')
    else:
        ax[0,0].plot(R.frequencyTimeSeries.projectedOriginal[ix,0],label='Full SPCA'); ax[0,1].imshow(np.abs(R.loadings[:,:,k]),aspect='auto'); ax[0,1].set_title('|A(0)|'); ax[0,2].imshow(np.abs(R.filters.dynamic[:,:,k]),aspect='auto'); ax[0,2].set_title('|B(0)|'); ax[1,1].imshow(np.abs(R.factors[:,:,k]),aspect='auto'); ax[1,1].set_title('|f(0)|'); ax[1,2].plot(R.frequencyTimeSeries.eigenvalues,'o-'); ax[1,2].set_title('Zero-lag covariance eigenvalues')
    ax[0,0].legend(); ax[0,0].set_title('Observed and reconstructed');
    for key in ('full','common','idio'): ax[1,0].plot(S.omega,np.trace(S[key],axis1=0,axis2=1).real,label=key)
    ax[1,0].set_title('CPSD trace'); ax[1,0].legend(); fig.tight_layout()
    fig2,ax=plt.subplots(2,2,figsize=(11,7)); fig2.suptitle(f'{R.method}: sensitivity and scenario generation')
    if R.method=='TwoSided':
        ax[0,0].plot(R.commonWithMean[ix,0],label='Baseline'); ax[0,0].plot(sens.commonAlternative[ix,0],label='Alternative q'); ax[0,1].plot(R.filters.lags,R.filters.common[0,0],label='Baseline'); ax[0,1].plot(R.filters.lags,sens.filterAlternative[0,0],label='Alternative')
    elif R.method=='OneSided':
        ax[0,0].plot(R.factors[ix,0],label='Baseline'); ax[0,0].plot(sens.factorsModified[ix,0],label='Scaled factor'); ax[0,1].plot(R.commonWithMean[ix,0],label='Baseline'); ax[0,1].plot(sens.commonModified[ix,0],label='Modified common')
    elif R.method=='Lee':
        ax[0,0].plot(R.factors[ix,0],label='Baseline'); ax[0,0].plot(sens.factorsPerturbed[ix,0],label='Perturbed'); ax[0,1].plot(sens.commonImpulseEffect[ix,0],label='Common response')
    else:
        ax[0,0].plot(S.omega,np.trace(S.full,axis1=0,axis2=1).real,label='Baseline'); ax[0,0].plot(S.omega,np.trace(sens.modifiedSpectrum,axis1=0,axis2=1).real,label='Modified CPSD'); ax[0,1].plot(sens.baselineSPCA.projectedStandardized[ix,0],label='Baseline SPCA'); ax[0,1].plot(sens.modifiedSPCA.projectedStandardized[ix,0],label='Modified SPCA')
    ax[0,0].legend(); ax[0,1].legend()
    if 'factorScenarios' in sens: ax[1,0].plot(sens.factorScenarios[ix,0,:]); ax[1,0].plot(R.factors[ix,0],color='k'); ax[1,0].set_title('Generated factor paths')
    else: ax[1,0].bar(np.arange(R.scenarios.shape[2]),R.scenarioDiagnostics.covarianceRelativeError); ax[1,0].set_title('Scenario covariance errors')
    ax[1,1].plot(R.scenarios[ix,0,:min(5,R.scenarios.shape[2])],alpha=.65); ax[1,1].plot(X[ix,0],color='k'); ax[1,1].set_title('Generated scenarios and observations'); fig2.tight_layout()
    return fig,fig2


def example_seasonality(plot=True):
    X,truth=demo_data(); T,n=X.shape; t=np.arange(T); i=2*np.pi*np.arange(1,n+1)/n
    seasonal=np.sin(2*np.pi*t[:,None]/24)*(.8+.2*np.cos(i))+np.cos(2*np.pi*t[:,None]/24)*(.3*np.sin(i)); trend=((t[:,None]-(T-1)/2)/T)*(.4+.1*np.cos(i)); raw=X+seasonal+trend
    adj,prep=preprocess_seasonality(raw,24,True); R=extract(adj,'Lee',q=2,m=16,f=40,var_lags=2); xi=residual_bootstrap(R.idiosyncratic,24,5,4301); Y=(R.common[:,:,None]+xi)*R.scale[None,:,None]+R.mean[None,:,None]; restored=restore_seasonality(Y,prep); error=np.linalg.norm(restore_seasonality(adj,prep)-raw)/np.linalg.norm(raw)
    print(f'[Seasonality] STL period=24, restoration error={error:.3g}; 5 restored scenarios')
    if plot:
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(2,2,figsize=(11,6)); ix=slice(0,250); ax[0,0].plot(raw[ix,0]); ax[0,0].set_title('Raw observations'); ax[0,1].plot(seasonal[ix,0],label='True'); ax[0,1].plot(prep.seasonal[ix,0],label='STL'); ax[0,1].legend(); ax[0,1].set_title('Seasonality'); ax[1,0].plot(adj[ix,0]); ax[1,0].set_title('Adjusted observations'); ax[1,1].plot(restored[ix,0,:]); ax[1,1].plot(raw[ix,0],color='k'); ax[1,1].set_title('Restored scenarios'); fig.tight_layout()
    return Result(raw=raw,adjusted=adj,preprocessing=prep,gdfm=R,scenariosAdjusted=Y,scenarios=restored,restorationError=error)


def run_all_examples(include_seasonality=False,plot=True):
    out=Result({m:example(m,plot) for m in ('TwoSided','OneSided','Lee','Frequency')})
    if include_seasonality: out['Seasonality']=example_seasonality(plot)
    return out
