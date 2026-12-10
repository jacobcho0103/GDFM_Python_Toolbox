"""Seasonal adjustment, Lee GDFM, and seasonal restoration."""
from gdfm.demos import example_seasonality

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    result = example_seasonality()
    plt.show()
