"""Independent seasonal preprocessing using statsmodels STL/MSTL."""
import numpy as np
from .core import Result, matrix, integer


def preprocess_seasonality(X, periods, remove_trend=False):
    """Remove fitted seasonal components, optionally trend, column by column."""
    from statsmodels.tsa.seasonal import STL, MSTL
    X=matrix(X); T,n=X.shape
    periods=tuple(integer(p,2,name='period') for p in np.atleast_1d(periods))
    if not periods or len(set(periods))!=len(periods) or T<3*max(periods):
        raise ValueError('Distinct periods and at least three cycles of the longest period required.')
    original_periods=periods; periods=tuple(sorted(periods)); trend=np.empty_like(X); seasonal=np.empty((T,n,len(periods))); remainder=np.empty_like(X)
    for j in range(n):
        fit=STL(X[:,j],period=periods[0]).fit() if len(periods)==1 else MSTL(X[:,j],periods=periods).fit()
        trend[:,j]=fit.trend; seasonal[:,j,:]=np.asarray(fit.seasonal).reshape(T,len(periods)); remainder[:,j]=fit.resid
    seasonal=seasonal[:,:,[periods.index(p) for p in original_periods]]; periods=original_periods
    total=seasonal.sum(axis=2); removed=total+trend if remove_trend else total
    return X-removed,Result(method="STL" if len(periods)==1 else "MSTL",inputSize=X.shape,trend=trend,seasonal=total,seasonalByPeriod=seasonal,remainder=remainder,removed=removed,periods=periods,removeTrend=bool(remove_trend))


def restore_seasonality(Y,prep):
    """Restore the fitted components in original units, on the same horizon."""
    Y=np.asarray(Y); removed=np.asarray(prep.removed)
    if Y.ndim not in (2,3) or Y.shape[:2]!=removed.shape or np.iscomplexobj(Y) or not np.isfinite(Y).all(): raise ValueError('Expected matching finite T-by-n or T-by-n-by-S data.')
    return Y+(removed if Y.ndim==2 else removed[:,:,None])
