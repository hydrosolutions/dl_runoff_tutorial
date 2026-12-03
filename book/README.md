# Deep learning for runoff forecasting

Learn to build and evaluate daily runoff models with Python. This HydroSolutions
pilot is for hydrologists who are comfortable reading basic Python and want
to compare model skill, inspect errors and transfer a workflow to a gauge
they know.

## Choose a learning path

| Path | Work through | What you should be able to explain |
| --- | --- | --- |
| First session · about 2½ hours | [Setup](setup.md), [regression](regression.md) and the [Nepal exercise](nepal.md) | Which information a one-day-ahead forecast can use, and how to compare it with persistence |
| Core modelling · about 9 hours for Notebooks 01–07 | [Prepare data](data.md), [train models](models.md) and [evaluate predictions](evaluation.md) | How data splits, model inputs and gauge coverage affect comparisons |
| Extensions | [Architectures, physics and uncertainty](extensions.md) and [skill over time](practice.md) | What extra checks are needed for quantiles, physical constraints and changing conditions |

This book explains the experiments and gives you questions to work through.
The code runs in marimo notebooks in the HydroSolutions repository. The
first session uses synthetic records and runs offline after installation.
The CAMELS-CH chapters simulate daily runoff using historical meteorology,
including inputs from the target day. The Nepal exercise issues a forecast
at the end of one day for the next day. [Tutorial repository](https://github.com/hydrosolutions/dl_runoff_tutorial)

Start by [launching the first session in Binder](binder.md) or
[setting up the tutorial locally](setup.md).
