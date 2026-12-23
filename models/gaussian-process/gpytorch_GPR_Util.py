#############################################################################
# gpytorch_GPR_Util.py
#
# Support classes for Gaussian Process Regression (GPR) classification
# Uses ScaleKernel + RBFKernel → enables .base_kernel and .outputscale
# Fully compatible with gpytorch_GPR.py
#
# Version: 1.4 (Final), Date: 2 November 2025
#############################################################################

import torch
import gpytorch


class GPRegressionModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super(GPRegressionModel, self).__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        # REQUIRED: ScaleKernel wraps RBF → enables .base_kernel.lengthscale
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())

        # MacKay's approximation parameters
        self.a = torch.nn.Parameter(torch.tensor(1.0))   # mean scaling
        self.b = torch.nn.Parameter(torch.tensor(0.0))   # bias
        self.c = torch.nn.Parameter(torch.tensor(torch.pi / 8))  # variance scaling

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)

    def predict_probability(self, x):
        self.eval()
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            pred = self.likelihood(self(x))
            pred_mean = pred.mean
            pred_var = pred.variance

        # Clamp c to prevent overflow/NaN
        self.c.data = torch.clamp(self.c.data, min=1e-6, max=20.0)

        numerator = pred_mean * self.a + self.b
        denominator = torch.sqrt(1 + (torch.pi * pred_var * self.c) / 8)
        prob = torch.sigmoid(numerator / denominator)
        return prob


class EarlyStopping:
    def __init__(self, patience=3):
        self.patience = patience
        self.best_loss = float('inf')
        self.patience_count = 0

    def check_early_stopping(self, iteration, loss_value):
        stop = False
        if iteration % 10 == 0:
            if loss_value < self.best_loss - 1e-4:
                self.best_loss = loss_value
                self.patience_count = 0
                print(f"Iter {iteration+1:4d} | Loss: {loss_value:.6f} | IMPROVED")
            else:
                self.patience_count += 1
                print(f"Iter {iteration+1:4d} | Loss: {loss_value:.6f} | NO IMPROVEMENT ({self.patience_count}/{self.patience})")
                if self.patience_count >= self.patience:
                    print(f"EARLY STOPPING at iteration {iteration+1}")
                    stop = True
        return stop

    def reset(self):
        self.best_loss = float('inf')
        self.patience_count = 0
