"""Run all five worked demonstrations."""
from gdfm.demos import run_all_examples

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    results = run_all_examples(include_seasonality=True)
    plt.show()
