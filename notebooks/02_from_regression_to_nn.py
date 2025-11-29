import marimo

__generated_with = "0.18.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # From Regression to Neural Networks: A Hydrologist's Guide

    In this notebook, we'll build intuition for neural networks by starting from something
    you already know well: **regression**. We'll see how a neural network is essentially
    a very flexible, layered regression model.

    ## Learning Objectives

    After completing this notebook, you will:

    1. **See the connection**: Understand how linear regression relates to a single neuron
    2. **Build intuition**: Visualize what "layers" and "activation functions" actually do
    3. **Compare approaches**: See side-by-side how traditional methods differ from DL
    4. **Understand training**: Learn how gradient descent is similar to model calibration
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 1. Starting Point: Linear Regression

    Let's start with the simplest model you know: **linear regression**.

    In hydrology, you might use this to predict runoff $Q$ from precipitation $P$:

    $$Q = w \cdot P + b$$

    Where:
    - $w$ is the slope (weight)
    - $b$ is the intercept (bias)

    This is exactly what a **single neuron** does! Let's see it in action.
    """)
    return


@app.cell
def _():
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    # Set up plotting style
    plt.rcParams['figure.figsize'] = (10, 5)
    plt.rcParams['figure.dpi'] = 100

    # Generate synthetic data: Q = 0.6 * P + noise (simplified rainfall-runoff)
    np.random.seed(42)
    n_samples = 100

    # Precipitation (mm/day)
    P = np.random.uniform(0, 50, n_samples)
    # Runoff with some noise (simplified: ~60% of precip becomes runoff)
    Q = 0.6 * P + np.random.normal(0, 3, n_samples)
    Q = np.maximum(Q, 0)  # No negative runoff

    print(f"Generated {n_samples} samples of P (precip) and Q (runoff)")
    print(f"P range: {P.min():.1f} - {P.max():.1f} mm/day")
    print(f"Q range: {Q.min():.1f} - {Q.max():.1f} mm/day")
    return P, Q, np, plt


@app.cell
def _(P, Q, np, plt):
    # ==========================================================================
    # Fit a simple linear regression manually using the least squares solution
    # ==========================================================================
    #
    # We want to find w and b that minimize the sum of squared errors:
    #   minimize Σ(Qᵢ - (w·Pᵢ + b))²
    #
    # The analytical solution (derived by setting derivatives to zero) gives us:
    #
    #   w = Cov(P, Q) / Var(P)
    #
    #       where Cov(P, Q) = covariance = E[(P - mean(P)) · (Q - mean(Q))]
    #             Var(P)    = variance   = E[(P - mean(P))²]
    #
    #       Intuition: Covariance measures how P and Q vary together.
    #                  Dividing by Var(P) normalizes for the spread of P.
    #                  Result: "for each unit increase in P, how much does Q increase?"
    #
    #   b = mean(Q) - w · mean(P)
    #       ↑ The intercept ensures the regression line passes through (mean(P), mean(Q))
    #
    # This is identical to what sklearn's LinearRegression does internally!
    # ==========================================================================

    # np.cov returns a 2x2 covariance matrix: [[Var(P), Cov(P,Q)], [Cov(Q,P), Var(Q)]]
    # We extract [0,1] to get Cov(P, Q)
    _w_manual = np.cov(P, Q)[0, 1] / np.var(P)
    _b_manual = np.mean(Q) - _w_manual * np.mean(P)

    # Predictions
    _Q_pred_linear = _w_manual * P + _b_manual

    # Plot
    _fig, _ax = plt.subplots()
    _ax.scatter(P, Q, alpha=0.6, label='Observed data')
    _ax.plot(sorted(P), _w_manual * np.sort(P) + _b_manual, 'r-', linewidth=2,
            label=f'Linear fit: Q = {_w_manual:.3f}·P + {_b_manual:.3f}')
    _ax.set_xlabel('Precipitation (mm/day)')
    _ax.set_ylabel('Runoff (mm/day)')
    _ax.set_title('Simple Linear Regression: P → Q')
    _ax.legend()
    _ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    print(f"\n📊 Linear Regression Results:")
    print(f"   Weight (w): {_w_manual:.4f}")
    print(f"   Bias (b):   {_b_manual:.4f}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### This IS a Neural Network!

    What we just computed is mathematically identical to a **single neuron**:

    ```
         ┌─────────────────┐
    P ──▶│  w·P + b = Q̂   │──▶ Q̂ (predicted runoff)
         └─────────────────┘
              neuron
    ```

    The neuron:
    1. Takes an input ($P$)
    2. Multiplies by a weight ($w$)
    3. Adds a bias ($b$)
    4. Outputs a prediction ($\hat{Q}$)

    > 💡 **Key insight**: A single neuron is just linear regression. Nothing magical here!
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 2. Adding Complexity: Multiple Inputs

    In real hydrology, runoff depends on more than just precipitation. Let's add temperature:

    $$Q = w_1 \cdot P + w_2 \cdot T + b$$

    This is **multiple linear regression**—and still just a single neuron with multiple inputs!

    ```
         ┌───────────────────────────┐
    P ──▶│                           │
         │  w₁·P + w₂·T + b = Q̂     │──▶ Q̂
    T ──▶│                           │
         └───────────────────────────┘
                   neuron
    ```
    """)
    return


@app.cell
def _(P, np, plt):
    # Add temperature as a second predictor
    # In reality, high T = more ET = less runoff (in summer)
    T = np.random.uniform(5, 25, len(P))  # Temperature in °C

    # Recompute Q with temperature effect (simplified)
    Q_with_T = 0.6 * P - 0.15 * T + 2 + np.random.normal(0, 2, len(P))
    Q_with_T = np.maximum(Q_with_T, 0)

    # ==========================================================================
    # Multiple Linear Regression using numpy's least squares solver
    # ==========================================================================
    #
    # We want to solve: Q = w1·P + w2·T + b
    #
    # This can be written in matrix form as: X @ weights = Q
    # where:
    #   X = [[P₁, T₁, 1],      (each row is one sample, shape: n_samples × 3)
    #        [P₂, T₂, 1],
    #        ...]
    #   weights = [w1, w2, b]   (the parameters we want to find, shape: 3)
    #   Q = [Q₁, Q₂, ...]        (observed runoff, shape: n_samples)
    #   @ denotes matrix multiplication
    #
    # np.linalg.lstsq finds weights that minimize ||X @ weights - Q||²
    # Returns: (solution, residuals, rank, singular_values) - we only need solution
    # ==========================================================================

    # Build the design matrix X: each column is a predictor, last column is 1s for bias
    X_multi = np.column_stack([P, T, np.ones(len(P))])

    # Solve the least squares problem: find weights that minimize squared error
    # The _, _, _ ignores the other return values (residuals, rank, singular values)
    weights_multi, _, _, _ = np.linalg.lstsq(X_multi, Q_with_T, rcond=None)

    # Unpack the weights into interpretable variable names
    _w1, _w2, _b_multi = weights_multi  # w1 for P, w2 for T, b_multi for bias

    # Generate predictions using matrix multiplication (@ is the matmul operator)
    # X_multi @ weights_multi computes: Q̂ᵢ = w1·Pᵢ + w2·Tᵢ + b for all samples at once
    # Equivalent to: np.dot(X_multi, weights_multi) or np.matmul(X_multi, weights_multi)
    Q_pred_multi = X_multi @ weights_multi

    # Visualization
    _fig, _axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: Q vs P colored by T
    _sc = _axes[0].scatter(P, Q_with_T, c=T, cmap='coolwarm', alpha=0.7)
    _axes[0].set_xlabel('Precipitation (mm/day)')
    _axes[0].set_ylabel('Runoff (mm/day)')
    _axes[0].set_title('Runoff vs Precipitation\n(colored by Temperature)')
    plt.colorbar(_sc, ax=_axes[0], label='Temperature (°C)')

    # Right: Predicted vs Observed
    _axes[1].scatter(Q_with_T, Q_pred_multi, alpha=0.6)
    _axes[1].plot([0, max(Q_with_T)], [0, max(Q_with_T)], 'r--', label='1:1 line')
    _axes[1].set_xlabel('Observed Runoff (mm/day)')
    _axes[1].set_ylabel('Predicted Runoff (mm/day)')
    _axes[1].set_title('Multiple Regression: P + T → Q')
    _axes[1].legend()

    plt.tight_layout()
    plt.show()

    print(f"\n📊 Multiple Regression Results:")
    print(f"   Q = {_w1:.3f}·P + {_w2:.3f}·T + {_b_multi:.3f}")
    print(f"   (Higher T → lower Q, as expected from ET effects)")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 3. The Limitation: Non-linear Relationships

    Here's where linear regression breaks down. Real hydrological processes are **non-linear**:

    - **Soil saturation**: Once soil is saturated, more precip → much more runoff
    - **Snowmelt**: Temperature threshold effects
    - **ET**: Non-linear relationship with temperature and humidity

    Let's see what happens when we try to fit a linear model to non-linear data:
    """)
    return


@app.cell
def _(np, plt):
    # Generate non-linear rainfall-runoff relationship
    # Mimics soil saturation: runoff increases sharply after threshold
    np.random.seed(123)

    P_nonlin = np.linspace(0, 60, 150)
    # Non-linear response: sigmoid-like curve
    Q_nonlin = 50 / (1 + np.exp(-0.15 * (P_nonlin - 30))) + np.random.normal(0, 2, len(P_nonlin))
    Q_nonlin = np.maximum(Q_nonlin, 0)

    # Fit linear regression
    w_lin = np.cov(P_nonlin, Q_nonlin)[0, 1] / np.var(P_nonlin)
    b_lin = np.mean(Q_nonlin) - w_lin * np.mean(P_nonlin)
    Q_lin_pred = w_lin * P_nonlin + b_lin

    # Plot
    _fig, _ax = plt.subplots(figsize=(10, 6))
    _ax.scatter(P_nonlin, Q_nonlin, alpha=0.5, label='Observed (non-linear)')
    _ax.plot(P_nonlin, Q_lin_pred, 'r-', linewidth=2, label='Linear fit (poor!)')
    _ax.axhline(y=25, color='gray', linestyle=':', alpha=0.5)
    _ax.axvline(x=30, color='gray', linestyle=':', alpha=0.5)
    _ax.annotate('Soil saturation\nthreshold', xy=(30, 25), xytext=(40, 15),
                 fontsize=10, arrowprops=dict(arrowstyle='->', color='gray'))
    _ax.set_xlabel('Precipitation (mm/day)')
    _ax.set_ylabel('Runoff (mm/day)')
    _ax.set_title('Non-linear Rainfall-Runoff: Linear Regression Fails!')
    _ax.legend()
    _ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    print("❌ Linear regression can't capture the saturation threshold!")
    print("   We need a way to model non-linear relationships...")
    return P_nonlin, Q_nonlin


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 4. The Solution: Activation Functions

    Neural networks solve this by adding **activation functions**—non-linear transformations
    applied after the weighted sum.

    Common activation functions:

    | Function | Formula | When to use |
    |----------|---------|-------------|
    | **ReLU** | $\max(0, x)$ | Hidden layers (most common) |
    | **Sigmoid** | $\frac{1}{1+e^{-x}}$ | Binary output, gates |
    | **Tanh** | $\frac{e^x - e^{-x}}{e^x + e^{-x}}$ | Hidden layers, centered output |

    Let's visualize these:
    """)
    return


@app.cell
def _(np, plt):
    # Visualize activation functions
    x_act = np.linspace(-5, 5, 200)

    # Define activation functions
    relu = np.maximum(0, x_act)
    sigmoid = 1 / (1 + np.exp(-x_act))
    tanh = np.tanh(x_act)

    _fig, _axes = plt.subplots(1, 3, figsize=(14, 4))

    _axes[0].plot(x_act, relu, 'b-', linewidth=2)
    _axes[0].set_title('ReLU: max(0, x)')
    _axes[0].set_xlabel('Input')
    _axes[0].set_ylabel('Output')
    _axes[0].axhline(0, color='gray', linewidth=0.5)
    _axes[0].axvline(0, color='gray', linewidth=0.5)
    _axes[0].grid(True, alpha=0.3)

    _axes[1].plot(x_act, sigmoid, 'g-', linewidth=2)
    _axes[1].set_title('Sigmoid: 1/(1+e⁻ˣ)')
    _axes[1].set_xlabel('Input')
    _axes[1].axhline(0.5, color='gray', linestyle=':', alpha=0.5)
    _axes[1].grid(True, alpha=0.3)

    _axes[2].plot(x_act, tanh, 'r-', linewidth=2)
    _axes[2].set_title('Tanh')
    _axes[2].set_xlabel('Input')
    _axes[2].axhline(0, color='gray', linewidth=0.5)
    _axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    print("💡 These non-linear functions allow neural networks to learn complex patterns!")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### A Neuron with Activation

    Now a neuron becomes:

    $$\text{output} = \sigma(w \cdot x + b)$$

    Where $\sigma$ is the activation function.

    ```
         ┌─────────────────────────────────┐
    x ──▶│  w·x + b  ──▶  σ(·)  ──▶ output │
         └─────────────────────────────────┘
              linear       activation
    ```

    > 🔑 **Key insight**: The activation function is what makes neural networks
    > able to learn non-linear relationships. Without it, stacking layers would
    > just give you another linear function!
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 5. Stacking Layers: The "Deep" in Deep Learning

    A single neuron with activation can model simple non-linearities. But for complex
    patterns (like rainfall-runoff with memory, seasonality, and thresholds), we need
    **multiple layers**.

    ```
    Input Layer      Hidden Layer 1     Hidden Layer 2     Output
        P ─────┐    ┌──○──┐            ┌──○──┐
               ├───▶│     │───────────▶│     │───────▶ Q̂
        T ─────┤    └──○──┘            └──○──┘
               │    ┌──○──┐            ┌──○──┐
        ET ────┘    │     │            │     │
                    └──○──┘            └──○──┘
    ```

    Each layer:
    1. Takes inputs from the previous layer
    2. Applies weights + bias
    3. Passes through activation function
    4. Outputs to next layer

    > 💡 **Hydrological analogy**: Think of layers like sequential processes.
    > Layer 1 might learn "precipitation partitioning", Layer 2 might learn
    > "storage dynamics", etc. (Though in reality, the network learns its own representations!)
    """)
    return


@app.cell
def _(P_nonlin, Q_nonlin, np, plt):
    # ==========================================================================
    # Simplified example: 2 neurons to understand exactly how ReLU creates bends
    # ==========================================================================
    #
    # Key insight: Each ReLU neuron creates ONE "hinge" (bend) in the output.
    # With 2 neurons, we get 2 bends - enough to create a simple S-curve!
    #
    # Let's see EXACTLY what each neuron contributes.
    # ==========================================================================

    # We'll work directly with P (no normalization) to keep things intuitive
    _P = P_nonlin

    # ==========================================================================
    # Network: 1 input → 2 hidden neurons (ReLU) → 1 output
    #
    # Each neuron computes: output = ReLU(w * P + b) = max(0, w * P + b)
    #
    # The "hinge point" (where ReLU switches from 0 to linear) is at P = -b/w
    # ==========================================================================

    # Neuron 1: Creates the initial rise
    # Hinge at P = -b1/w1 = -(-15)/1 = 15 mm/day
    w1, b1 = 1.0, -15.0   # Activates when P > 15

    # Neuron 2: Creates the flattening (saturation)
    # Hinge at P = -b2/w2 = -(-45)/1 = 45 mm/day
    # NEGATIVE output weight will subtract from the rising slope
    w2, b2 = 1.0, -45.0   # Activates when P > 45

    # Output weights: how much each neuron contributes to final Q
    out1 = 1.2   # Neuron 1 adds to Q (positive slope)
    out2 = -0.8  # Neuron 2 subtracts from Q (reduces slope → saturation)
    bias_out = 5.0  # Base runoff level

    # Store parameters in a dictionary (will be reused for training later!)
    relu_params = {
        'w1': w1, 'b1': b1,
        'w2': w2, 'b2': b2,
        'out1': out1, 'out2': out2,
        'bias_out': bias_out,
    }

    # ==========================================================================
    # Forward pass - compute each neuron's contribution separately
    # ==========================================================================

    # Neuron 1: ReLU(w1 * P + b1)
    _z1 = w1 * _P + b1           # Linear transformation
    _h1 = np.maximum(0, _z1)     # ReLU activation
    _contrib1 = out1 * _h1       # Contribution to output

    # Neuron 2: ReLU(w2 * P + b2)
    _z2 = w2 * _P + b2
    _h2 = np.maximum(0, _z2)
    _contrib2 = out2 * _h2       # Note: out2 is NEGATIVE

    # Final output: sum of contributions + bias
    _Q_nn = bias_out + _contrib1 + _contrib2

    # ==========================================================================
    # Visualization: Show each neuron's contribution
    # ==========================================================================

    _fig, _axes = plt.subplots(2, 2, figsize=(12, 10))

    # Top-left: Neuron 1 activation
    _axes[0, 0].plot(_P, _h1, 'b-', linewidth=2)
    _axes[0, 0].axvline(x=15, color='b', linestyle='--', alpha=0.5, label='Hinge at P=15')
    _axes[0, 0].set_xlabel('Precipitation (mm/day)')
    _axes[0, 0].set_ylabel('Neuron 1 activation')
    _axes[0, 0].set_title('Neuron 1: ReLU(1.0·P - 15)\nActivates when P > 15')
    _axes[0, 0].legend()
    _axes[0, 0].grid(True, alpha=0.3)

    # Top-right: Neuron 2 activation
    _axes[0, 1].plot(_P, _h2, 'r-', linewidth=2)
    _axes[0, 1].axvline(x=45, color='r', linestyle='--', alpha=0.5, label='Hinge at P=45')
    _axes[0, 1].set_xlabel('Precipitation (mm/day)')
    _axes[0, 1].set_ylabel('Neuron 2 activation')
    _axes[0, 1].set_title('Neuron 2: ReLU(1.0·P - 45)\nActivates when P > 45')
    _axes[0, 1].legend()
    _axes[0, 1].grid(True, alpha=0.3)

    # Bottom-left: Individual contributions to output
    _axes[1, 0].plot(_P, _contrib1, 'b-', linewidth=2, label=f'Neuron 1 × {out1} (adds slope)')
    _axes[1, 0].plot(_P, _contrib2, 'r-', linewidth=2, label=f'Neuron 2 × {out2} (subtracts slope)')
    _axes[1, 0].axhline(y=0, color='gray', linewidth=0.5)
    _axes[1, 0].axvline(x=15, color='b', linestyle='--', alpha=0.3)
    _axes[1, 0].axvline(x=45, color='r', linestyle='--', alpha=0.3)
    _axes[1, 0].set_xlabel('Precipitation (mm/day)')
    _axes[1, 0].set_ylabel('Contribution to Q')
    _axes[1, 0].set_title('Each Neuron\'s Contribution to Output')
    _axes[1, 0].legend()
    _axes[1, 0].grid(True, alpha=0.3)

    # Bottom-right: Final output vs data
    _axes[1, 1].scatter(_P, Q_nonlin, alpha=0.5, label='Observed data', color='gray')
    _axes[1, 1].plot(_P, _Q_nn, 'g-', linewidth=3, label='Neural network (2 neurons)')
    _axes[1, 1].axvline(x=15, color='b', linestyle='--', alpha=0.3, label='Bend 1 (P=15)')
    _axes[1, 1].axvline(x=45, color='r', linestyle='--', alpha=0.3, label='Bend 2 (P=45)')
    _axes[1, 1].set_xlabel('Precipitation (mm/day)')
    _axes[1, 1].set_ylabel('Runoff (mm/day)')
    _axes[1, 1].set_title('Combined Output: Piecewise Linear Approximation')
    _axes[1, 1].legend()
    _axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    print("🔑 KEY INSIGHTS:")
    print("   • Neuron 1 (positive output weight): Creates upward slope after P=15")
    print("   • Neuron 2 (NEGATIVE output weight): Reduces slope after P=45 → saturation!")
    print("   • Combined: 3 regions with different slopes (flat → steep → gentle)")
    print("\n   More neurons = more bends = smoother approximation of any curve!")

    # Return the parameters so the training cell can use them!
    return (relu_params,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### What About Sigmoid Activation?

    ReLU creates **sharp bends** (piecewise linear). But sigmoid creates **smooth S-curves**!

    Let's see the same 2-neuron example with sigmoid activation:
    """)
    return


@app.cell
def _(P_nonlin, Q_nonlin, np, plt):
    # ==========================================================================
    # Same example but with SIGMOID activation instead of ReLU
    # ==========================================================================
    #
    # Sigmoid: σ(x) = 1 / (1 + e^(-x))
    #
    # Key differences from ReLU:
    # - Output is bounded between 0 and 1 (smooth S-curve)
    # - No sharp "hinge" - gradual transition
    # - The bias controls WHERE the transition happens
    # - The weight controls HOW STEEP the transition is
    # ==========================================================================

    _P = P_nonlin

    # Define sigmoid function
    def _sigmoid(x):
        return 1 / (1 + np.exp(-x))

    # Neuron 1: Creates the initial rise
    # Transition centered at P = 20 mm/day (controlled by bias)
    # Steepness controlled by weight
    _w1_sig, _b1_sig = 0.2, -4.0   # Transition at P ≈ 20 (where 0.2*P - 4 = 0)

    # Neuron 2: Creates additional rise at higher P
    _w2_sig, _b2_sig = 0.15, -6.0  # Transition at P ≈ 40

    # Output weights and bias
    _out1_sig = 35.0   # Scale neuron 1's contribution
    _out2_sig = 20.0   # Scale neuron 2's contribution
    _bias_out_sig = 0.0

    # ==========================================================================
    # Forward pass with sigmoid
    # ==========================================================================

    # Neuron 1: sigmoid(w1 * P + b1)
    _z1_sig = _w1_sig * _P + _b1_sig
    _h1_sig = _sigmoid(_z1_sig)
    _contrib1_sig = _out1_sig * _h1_sig

    # Neuron 2: sigmoid(w2 * P + b2)
    _z2_sig = _w2_sig * _P + _b2_sig
    _h2_sig = _sigmoid(_z2_sig)
    _contrib2_sig = _out2_sig * _h2_sig

    # Final output
    _Q_nn_sig = _bias_out_sig + _contrib1_sig + _contrib2_sig

    # ==========================================================================
    # Visualization
    # ==========================================================================

    _fig, _axes = plt.subplots(2, 2, figsize=(12, 10))

    # Top-left: Neuron 1 activation (sigmoid)
    _axes[0, 0].plot(_P, _h1_sig, 'b-', linewidth=2)
    _axes[0, 0].axvline(x=20, color='b', linestyle='--', alpha=0.5, label='Midpoint at P≈20')
    _axes[0, 0].axhline(y=0.5, color='gray', linestyle=':', alpha=0.5)
    _axes[0, 0].set_xlabel('Precipitation (mm/day)')
    _axes[0, 0].set_ylabel('Neuron 1 activation')
    _axes[0, 0].set_title('Neuron 1: σ(0.2·P - 4)\nSmooth transition around P≈20')
    _axes[0, 0].legend()
    _axes[0, 0].grid(True, alpha=0.3)
    _axes[0, 0].set_ylim(-0.05, 1.05)

    # Top-right: Neuron 2 activation (sigmoid)
    _axes[0, 1].plot(_P, _h2_sig, 'r-', linewidth=2)
    _axes[0, 1].axvline(x=40, color='r', linestyle='--', alpha=0.5, label='Midpoint at P≈40')
    _axes[0, 1].axhline(y=0.5, color='gray', linestyle=':', alpha=0.5)
    _axes[0, 1].set_xlabel('Precipitation (mm/day)')
    _axes[0, 1].set_ylabel('Neuron 2 activation')
    _axes[0, 1].set_title('Neuron 2: σ(0.15·P - 6)\nSmooth transition around P≈40')
    _axes[0, 1].legend()
    _axes[0, 1].grid(True, alpha=0.3)
    _axes[0, 1].set_ylim(-0.05, 1.05)

    # Bottom-left: Individual contributions
    _axes[1, 0].plot(_P, _contrib1_sig, 'b-', linewidth=2, label=f'Neuron 1 × {_out1_sig}')
    _axes[1, 0].plot(_P, _contrib2_sig, 'r-', linewidth=2, label=f'Neuron 2 × {_out2_sig}')
    _axes[1, 0].axvline(x=20, color='b', linestyle='--', alpha=0.3)
    _axes[1, 0].axvline(x=40, color='r', linestyle='--', alpha=0.3)
    _axes[1, 0].set_xlabel('Precipitation (mm/day)')
    _axes[1, 0].set_ylabel('Contribution to Q')
    _axes[1, 0].set_title('Each Neuron\'s Contribution (Sigmoid)')
    _axes[1, 0].legend()
    _axes[1, 0].grid(True, alpha=0.3)

    # Bottom-right: Final output vs data
    _axes[1, 1].scatter(_P, Q_nonlin, alpha=0.5, label='Observed data', color='gray')
    _axes[1, 1].plot(_P, _Q_nn_sig, 'purple', linewidth=3, label='Sigmoid network (2 neurons)')
    _axes[1, 1].set_xlabel('Precipitation (mm/day)')
    _axes[1, 1].set_ylabel('Runoff (mm/day)')
    _axes[1, 1].set_title('Combined Output: Smooth S-Curve')
    _axes[1, 1].legend()
    _axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    print("🔑 SIGMOID vs ReLU:")
    print("   • Sigmoid: Smooth transitions, bounded output (0 to 1)")
    print("   • ReLU: Sharp hinges, unbounded output")
    print("   • Sigmoid naturally creates S-curves (like our saturation data!)")
    print("   • ReLU approximates curves with many small linear segments")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Why ReLU is More Common Today

    Despite sigmoid's smooth curves, **ReLU is preferred** in modern deep learning:

    | Aspect | ReLU | Sigmoid |
    |--------|------|---------|
    | **Computation** | Fast (just max) | Slower (exponential) |
    | **Gradient flow** | No saturation for positive values | Saturates → vanishing gradients |
    | **Sparsity** | Many neurons output 0 | All neurons always active |
    | **Deep networks** | Works well | Struggles with many layers |

    > 💡 **For hydrology**: Sigmoid's S-curve shape is intuitive for saturation processes,
    > but ReLU trains faster and works better in deep networks. With enough ReLU neurons,
    > you can approximate any smooth curve anyway!
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 6. Training = Calibration

    How does a neural network find the right weights? The same way you calibrate
    a hydrological model: **minimize the error between predictions and observations**.

    ### The Training Process

    | Step | Deep Learning Term | Hydrology Equivalent |
    |------|-------------------|---------------------|
    | 1 | **Forward pass** | Run the model with current parameters |
    | 2 | **Compute loss** | Calculate objective function (NSE, MSE, etc.) |
    | 3 | **Backpropagation** | Compute sensitivity of loss to each parameter |
    | 4 | **Update weights** | Adjust parameters to reduce loss |
    | 5 | Repeat | Iterate until convergence |

    ### Loss Functions

    Just like in calibration, we need to define what "good" means:

    | Loss Function | Formula | When to Use |
    |--------------|---------|-------------|
    | **MSE** | $\frac{1}{n}\sum(y - \hat{y})^2$ | General purpose |
    | **MAE** | $\frac{1}{n}\sum|y - \hat{y}|$ | Robust to outliers |
    | **NSE-based** | $1 - \frac{\sum(y-\hat{y})^2}{\sum(y-\bar{y})^2}$ | Hydrological skill |

    > 💡 **Key insight**: If you've ever used SCE-UA, DREAM, or any calibration algorithm,
    > you understand the core concept. Neural networks just use **gradient descent**—which
    > is like having an analytical derivative to guide the search direction.
    """)
    return


@app.cell
def _(P_nonlin, Q_nonlin, np, plt, relu_params):
    # ==========================================================================
    # REAL training of our 2-neuron network using gradient descent!
    # ==========================================================================
    #
    # We'll train a simple network to fit the nonlinear rainfall-runoff data.
    # This is EXACTLY what calibration does: adjust parameters to minimize error.
    #
    # Network: P → [2 ReLU neurons] → Q
    # Parameters to learn: w1, b1, w2, b2, out1, out2, bias_out (7 parameters)
    # ==========================================================================

    # Prepare data
    _P = P_nonlin.copy()
    _Q = Q_nonlin.copy()

    # Initialize with the hand-tuned values from the ReLU example cell!
    # This shows how training REFINES an initial guess (like calibration).
    # We make a copy so we don't modify the original parameters.
    _params = relu_params.copy()

    def forward(_P, _params):
        """Forward pass: compute predictions given inputs and parameters"""
        # Neuron 1
        z1 = _params['w1'] * _P + _params['b1']
        h1 = np.maximum(0, z1)  # ReLU

        # Neuron 2
        z2 = _params['w2'] * _P + _params['b2']
        h2 = np.maximum(0, z2)  # ReLU

        # Output
        Q_pred = _params['out1'] * h1 + _params['out2'] * h2 + _params['bias_out']
        return Q_pred, h1, h2, z1, z2

    def compute_loss(_Q_pred, _Q_true):
        """MSE loss - same as calibration objective function"""
        return np.mean((_Q_pred - _Q_true) ** 2)

    def compute_gradients(_P, _Q, _params):
        """
        Compute gradients of loss with respect to each parameter.
        This is what backpropagation does automatically in PyTorch!
        Here we do it manually to show the concept.
        """
        Q_pred, h1, h2, z1, z2 = forward(_P, _params)
        n = len(_P)

        # Gradient of loss w.r.t. predictions: d(MSE)/d(Q_pred) = 2/n * (Q_pred - Q)
        dL_dQ = 2 / n * (Q_pred - _Q)

        # Gradients for output layer
        dL_d_out1 = np.sum(dL_dQ * h1)
        dL_d_out2 = np.sum(dL_dQ * h2)
        dL_d_bias_out = np.sum(dL_dQ)

        # Gradients for hidden layer (through ReLU)
        # ReLU gradient: 1 if z > 0, else 0
        dL_dh1 = dL_dQ * _params['out1']
        dL_dh2 = dL_dQ * _params['out2']

        dh1_dz1 = (z1 > 0).astype(float)  # ReLU derivative
        dh2_dz2 = (z2 > 0).astype(float)

        dL_dz1 = dL_dh1 * dh1_dz1
        dL_dz2 = dL_dh2 * dh2_dz2

        # Gradients for input weights and biases
        dL_d_w1 = np.sum(dL_dz1 * _P)
        dL_d_b1 = np.sum(dL_dz1)
        dL_d_w2 = np.sum(dL_dz2 * _P)
        dL_d_b2 = np.sum(dL_dz2)

        return {
            'w1': dL_d_w1, 'b1': dL_d_b1,
            'w2': dL_d_w2, 'b2': dL_d_b2,
            'out1': dL_d_out1, 'out2': dL_d_out2,
            'bias_out': dL_d_bias_out
        }

    # ==========================================================================
    # Training loop - this is like running SCE-UA or any calibration algorithm
    # ==========================================================================

    learning_rate = 0.0001  # Step size (like in optimization algorithms)
    n_epochs = 500

    # Track history for plotting
    loss_history = []
    param_history = {key: [] for key in _params.keys()}

    for epoch in range(n_epochs):
        # Forward pass: run model
        Q_pred, _, _, _, _ = forward(_P, _params)

        # Compute loss: how wrong are we?
        loss = compute_loss(Q_pred, _Q)
        loss_history.append(loss)

        # Store parameter values
        for key in _params:
            param_history[key].append(_params[key])

        # Compute gradients: which direction to adjust each parameter?
        grads = compute_gradients(_P, _Q, _params)

        # Update parameters: take a step in the direction that reduces loss
        for key in _params:
            _params[key] -= learning_rate * grads[key]

    # Final predictions after training
    Q_pred_final, _, _, _, _ = forward(_P, _params)

    # ==========================================================================
    # Visualization: Training progress
    # ==========================================================================

    _fig, _axes = plt.subplots(1, 3, figsize=(15, 4))

    # Left: Loss curve (like calibration objective function over iterations)
    _axes[0].plot(loss_history, 'b-', linewidth=2)
    _axes[0].set_xlabel('Epoch (training iteration)')
    _axes[0].set_ylabel('Loss (MSE)')
    _axes[0].set_title('Training Progress: Loss Decreases\n(like calibration objective function)')
    _axes[0].set_yscale('log')
    _axes[0].grid(True, alpha=0.3)

    # Middle: Parameter convergence (like watching calibration parameters converge)
    _axes[1].plot(param_history['out1'], label='out1 (neuron 1 weight)', alpha=0.8)
    _axes[1].plot(param_history['out2'], label='out2 (neuron 2 weight)', alpha=0.8)
    _axes[1].plot(param_history['bias_out'], label='bias', alpha=0.8)
    _axes[1].set_xlabel('Epoch')
    _axes[1].set_ylabel('Parameter value')
    _axes[1].set_title('Parameter Convergence\n(like calibration finding optimal values)')
    _axes[1].legend(fontsize=8)
    _axes[1].grid(True, alpha=0.3)

    # Right: Final fit
    _axes[2].scatter(_P, _Q, alpha=0.5, label='Observed', color='gray')
    _axes[2].plot(np.sort(_P), Q_pred_final[np.argsort(_P)], 'g-', linewidth=3,
                  label=f'Trained NN (MSE={loss_history[-1]:.1f})')
    _axes[2].set_xlabel('Precipitation (mm/day)')
    _axes[2].set_ylabel('Runoff (mm/day)')
    _axes[2].set_title('Result: Trained Model Fits Data!')
    _axes[2].legend()
    _axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    print("📈 REAL training with gradient descent!")
    print(f"   Started with hand-tuned parameters → MSE = {loss_history[0]:.1f}")
    print(f"   After {n_epochs} iterations        → MSE = {loss_history[-1]:.1f}")
    print("\n   Training REFINED our initial guess - just like calibration fine-tunes")
    print("   parameter values to better match observations!")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 7. Comparison: Traditional Methods vs Deep Learning

    Let's put it all together with a comprehensive comparison:

    | Aspect | Linear Regression | Conceptual Model (HBV) | Deep Learning (LSTM) |
    |--------|------------------|----------------------|---------------------|
    | **Parameters** | Few (weights, bias) | ~10-20 (calibrated) | Thousands-millions |
    | **Structure** | Fixed (linear) | Fixed (buckets, fluxes) | Learned from data |
    | **Non-linearity** | ❌ None | ✅ Built into equations | ✅ Via activations |
    | **Memory** | ❌ None (unless lagged) | ✅ Via storages | ✅ Via hidden states |
    | **Interpretability** | ✅ High | ✅ High (process-based) | ❌ Low (black box) |
    | **Data needs** | Low | Moderate | High |
    | **Extrapolation** | Poor | Good (within structure) | Poor |
    | **Calibration** | Analytical solution | Optimization (SCE-UA) | Gradient descent |

    ### When to Use What?

    | Situation | Recommended Approach |
    |-----------|---------------------|
    | Limited data, need interpretability | Conceptual model |
    | Abundant data, prediction focus | Deep learning |
    | Need physical consistency | Conceptual or hybrid |
    | Exploring new relationships | Start with regression/ML |
    | Operational forecasting at scale | Deep learning |
    | Scenario analysis (land use, climate) | Conceptual/distributed |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 8. The LSTM: A Neuron with Memory

    For time series like runoff, we need models that remember the past. Enter the
    **Long Short-Term Memory (LSTM)** network.

    ### Why Memory Matters in Hydrology

    - Yesterday's rainfall affects today's runoff (soil moisture!)
    - Snowpack accumulates over weeks/months
    - Groundwater responds slowly to recharge

    ### LSTM: Key Concepts

    An LSTM has a **cell state** that acts like storage in a conceptual model:

    ```
    ┌──────────────────────────────────────┐
    │              LSTM Cell               │
    │  ┌─────────────────────────────────┐ │
    │  │     Cell State (memory)         │ │  ← Like soil moisture storage
    │  └─────────────────────────────────┘ │
    │       ↑           ↑          ↓       │
    │   [forget]    [input]    [output]    │  ← "Gates" control information flow
    │     gate       gate       gate       │
    └──────────────────────────────────────┘
    ```

    | LSTM Component | Hydrological Analogy |
    |----------------|---------------------|
    | **Cell state** | Catchment storage (soil moisture, groundwater) |
    | **Forget gate** | Drainage, ET (what leaves storage) |
    | **Input gate** | Infiltration (what enters storage) |
    | **Output gate** | Runoff generation (what becomes output) |

    > 💡 **Key insight**: LSTMs learn their own "conceptual model" of storage and
    > release, but with far more flexibility than our predefined bucket structures.

    ### Why No LSTM Code Example Here?

    You might wonder why we don't demonstrate an LSTM with code in this notebook, like we
    did with the simple neural network above. The reason is **data structure**:

    - Our synthetic data (random P → Q pairs) has **no temporal history**. Each point is
      independent—there's no "yesterday" that influences "today."
    - LSTMs are designed for **sequential data** where the order matters and past values
      carry information about the future.
    - With random data, an LSTM would have nothing meaningful to "remember."

    In **Notebook 03**, we'll load real CAMELS-CH time series data where:
    - Precipitation accumulates over time
    - Soil moisture evolves day-to-day
    - Yesterday's conditions influence today's runoff

    That's when we'll build and train our first LSTM—with data that actually benefits
    from memory!
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 9. Interactive Summary: Building Your Intuition

    Let's summarize the progression we've covered:

    ```
    LINEAR REGRESSION          →    NEURAL NETWORK         →    LSTM
    Q = w·P + b                     Multiple layers             Memory + layers
                                    + activations

    ✅ Simple                       ✅ Non-linear              ✅ Non-linear
    ❌ Linear only                  ✅ Universal approx.       ✅ Universal approx.
    ❌ No memory                    ❌ No built-in memory      ✅ Built-in memory

    Like: y = mx + b               Like: Complex transfer      Like: Conceptual model
                                   function                    with flexible structure
    ```

    ### The Mental Model

    Think of a neural network as:

    1. **A regression** at its core (weighted sums)
    2. **With non-linearity** (activation functions enable complex patterns)
    3. **Stacked in layers** (each layer learns different features)
    4. **With memory** (LSTM adds temporal dynamics)
    5. **Calibrated via gradient descent** (automated parameter optimization)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 10. What's Next?

    Now that you understand the conceptual foundation, in **Notebook 03** we'll:

    - Download and explore the CAMELS-CH dataset
    - Prepare real hydrological data for deep learning
    - Create proper train/validation/test splits for time series
    - Build our data pipeline for LSTM training

    You now have the mental model to understand what we're building!

    ---

    ## Key Takeaways

    1. **A neuron = weighted sum + activation** (like fancy regression)
    2. **Layers = composing simple functions** into complex ones
    3. **Training = calibration** via gradient descent
    4. **LSTM = neural network with memory** (like conceptual model storage)
    5. **Deep learning is not magic**—it's flexible function approximation!

    ---

    ## References

    - Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.
      [Chapter 6: Deep Feedforward Networks](https://www.deeplearningbook.org/contents/mlp.html)
    - Hochreiter, S., & Schmidhuber, J. (1997). "Long Short-Term Memory." *Neural Computation*.
    - Colah's Blog: [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)
      (Excellent visual explanation!)
    """)
    return


if __name__ == "__main__":
    app.run()
