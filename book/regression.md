# From regression to neural networks

Start with a model that predicts runoff from precipitation using a slope and
intercept. Squared error gives you a concrete way to decide whether a new
slope or intercept improves the fit. A linear neuron with one input follows
the same calculation. Layers of neurons and nonlinear activation functions
let the model learn a more flexible response.

Run the regression, neural-network and gradient-descent examples in Notebook 02.

```sh
uv run --locked marimo edit notebooks/02_from_regression_to_nn.py
```

1. Change the slope or intercept manually. Look at the fitted line and the
   residuals before comparing the loss.
2. Run gradient descent from an initial guess. Identify which parameters the
   optimizer updates and which settings you would choose yourself.
3. Compare the predictions from the linear and nonlinear models. Explain
   where the flexibility helps and where the remaining errors are largest.

The examples use synthetic data. The fitting steps illustrate how a model
learns from observations. For a forecast, you will also need to decide which
inputs are available at the moment you issue it.
[Notebook 02 · From regression to neural networks](https://github.com/hydrosolutions/dl_runoff_tutorial/blob/main/notebooks/02_from_regression_to_nn.py)

Apply that distinction in the [Nepal exercise](nepal.md).
