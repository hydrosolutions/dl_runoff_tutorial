# Deep learning for runoff forecasting

Learn to build and evaluate daily runoff models with Python. This HydroSolutions
pilot is for hydrologists who are comfortable reading basic Python and want
to compare model skill, inspect errors and transfer a workflow to a gauge
they know.

## Read the first three notebooks

1. [Notebook 01 · Introduction](notebooks/01_introduction.ipynb)
2. [Notebook 02 · From regression to neural networks](notebooks/02_from_regression_to_nn.ipynb)
3. [Notebook 16 · Forecast runoff at a Nepal gauge](notebooks/16_nepal_transfer_exercise.ipynb)

Use the power button at the top of any of these three notebook pages to
start a temporary Jupyter kernel and run the cells on the page. Binder runs
the Python code, and the first connection can take several minutes.
[In-page execution guide](binder.md)

All 16 notebooks are available under their chapters in the navigation.
Use the [local setup](setup.md) to run the longer modelling notebooks and
work with authorized station data.

## Choose a learning path

| Path | Work through | What you should be able to explain |
| --- | --- | --- |
| First session · about 2½ hours | [Setup](setup.md), [regression](regression.md) and the [Nepal exercise](nepal.md) | Which information a one-day-ahead forecast can use, and how to compare it with persistence |
| Core modelling · about 9 hours for Notebooks 01–07 | [Prepare data](data.md), [train models](models.md) and [evaluate predictions](evaluation.md) | How data splits, model inputs and gauge coverage affect comparisons |
| Extensions | [Architectures, physics and uncertainty](extensions.md) and [skill over time](practice.md) | What extra checks are needed for quantiles, physical constraints and changing conditions |

The CAMELS-CH chapters simulate daily runoff using historical meteorology,
including inputs from the target day. The Nepal exercise issues a forecast
at the end of one day for the next day. [Tutorial repository](https://github.com/hydrosolutions/dl_runoff_tutorial)
