"""Command-line installation and demonstration entry point."""
import argparse
import numpy as np
from .demos import run_all_examples


def check_installation(include_seasonality=True):
    """Run demonstrations and check central numerical identities."""
    results=run_all_examples(include_seasonality,plot=False)
    for name,R in results.items():
        if name=='Seasonality': np.testing.assert_allclose(R.restorationError,0,atol=1e-12)
        elif name=='Frequency':
            np.testing.assert_allclose(R.frequencyTimeSeries.projectedOriginal,R.input,atol=1e-10)
            assert R.exampleSensitivity.synthesis.relativeEnsembleCovarianceError<.1
        else:
            np.testing.assert_allclose(R.reconstruction,R.input,atol=1e-10)
            if name=='Lee':
                p=R.var.varLags
                np.testing.assert_allclose(R.shocks[p:]@R.shockLoading.T,R.innovations[p:],atol=1e-10)
        assert np.isfinite(R.scenarios).all()
        print(f'PASS: {name}')
    print('GDFM installation checks completed successfully.')
    return results


def main():
    p=argparse.ArgumentParser(description='GDFM Python Toolbox'); p.add_argument('--plot',action='store_true'); p.add_argument('--no-seasonality',action='store_true'); args=p.parse_args()
    if args.plot:
        run_all_examples(not args.no_seasonality,True)
        import matplotlib.pyplot as plt
        plt.show()
    else: check_installation(not args.no_seasonality)

if __name__=='__main__': main()
