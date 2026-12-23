#############################################################################
# gpytorch_GPR.py
#
# Gaussian Process Classification via GPR
# FINAL FIXED: No duplicate functions, correct indentation
# Version: 1.7 (Final), Date: 2 November 2025
#############################################################################

import sys
import time
import torch
import gpytorch
import numpy as np
import pandas as pd
from ModelEvaluator import ModelEvaluator
from gpytorch_GPR_Util import GPRegressionModel, EarlyStopping
from DataReader import CSV_DataReader


class GPR:
    MAX_TRAIN_DATA = 500
    LEARNING_RATE = 0.03
    MAX_NUM_EPOCHS = 1600
    
    USE_MACKAY_APPROXIMATION = True
    device = None

    def __init__(self, datafile_train, datafile_test):
        self.reader = CSV_DataReader()

        X_train, Y_train = self.load_data(datafile_train, is_training=True)
        X_test, Y_test = self.load_data(datafile_test, is_training=False)

        print(f"\n{len(X_train)} training instances")
        print(f"{len(X_test)} test instances")

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

        X_train = torch.Tensor(X_train).to(self.device)
        Y_train = torch.Tensor(Y_train.values.flatten()).to(self.device)
        X_test = torch.Tensor(X_test).to(self.device)
        Y_test = torch.Tensor(Y_test.values.flatten()).to(self.device)

        model, likelihood, training_time = self.train_GPR(X_train, Y_train)
        self.evaluate_GPR(X_test, Y_test, model, likelihood, training_time)

    def load_data(self, csv_file, is_training=True):
        print(f"\nLOADING {'TRAIN' if is_training else 'TEST'} data from: {csv_file}")
        X, y = self.reader.load_data(csv_file, standardise=True)

        if is_training and len(X) > self.MAX_TRAIN_DATA:
            idx = np.random.choice(len(X), self.MAX_TRAIN_DATA, replace=False)
            X = X[idx]
            y = y[idx]
            print(f"Sampled to {self.MAX_TRAIN_DATA} instances")

        y = pd.DataFrame(y, columns=['target'])
        print(f"Loaded {len(X)} samples, {X.shape[1]} features")
        return X, y

    def get_gaussian_probability_density(self, x, mean, var):
        e_val = -np.power((x - mean), 2) / (2 * var)
        return (1 / (np.sqrt(2 * np.pi * var))) * np.exp(e_val)

    def train_GPR(self, X_train, y_train):
        print("\nTRAINING Gaussian Process model...")
        training_time = time.time()

        likelihood = gpytorch.likelihoods.GaussianLikelihood().to(self.device)
        model = GPRegressionModel(X_train, y_train, likelihood).to(self.device)
        es = EarlyStopping()

        model.train()
        likelihood.train()

        optimizer = torch.optim.Adam(model.parameters(), lr=self.LEARNING_RATE)
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

        for i in range(self.MAX_NUM_EPOCHS):
            optimizer.zero_grad()
            output = model(X_train)
            loss = -mll(output, y_train)
            loss.backward()
            optimizer.step()
            if es.check_early_stopping(i, loss.item()):
                break

        print("\nGaussian Process learnt parameters:")
        print(f"Lengthscale = {model.covar_module.base_kernel.lengthscale.item():.6f}")
        print(f"Outputscale = {model.covar_module.outputscale.item():.6f}")
        print(f"Noise = {model.likelihood.noise.item():.6f}")

        if self.USE_MACKAY_APPROXIMATION:
            for p in model.mean_module.parameters(): p.requires_grad = False
            for p in model.covar_module.parameters(): p.requires_grad = False

            optimizer2 = torch.optim.Adam([model.a, model.b, model.c], lr=self.LEARNING_RATE)
            bce = torch.nn.BCELoss()
            es.reset()

            for i in range(self.MAX_NUM_EPOCHS):
                optimizer2.zero_grad()
                probs = model.predict_probability(X_train)
                loss = bce(probs, y_train)
                loss.backward()
                optimizer2.step()
                if es.check_early_stopping(i, loss.item()):
                    break

            print(f"Scaling factors: a={model.a.item():.4f}, b={model.b.item():.4f}, c={model.c.item():.4f}")

        training_time = time.time() - training_time
        return model, likelihood, training_time

    def evaluate_GPR(self, X_test, Y_test, model, likelihood, training_time):
        print("\nEVALUATING Gaussian Process model...")
        test_time = time.time()
        model.eval()
        likelihood.eval()

        Y_true = Y_test.cpu().numpy()
        Y_pred = []
        Y_prob = []

        for values in X_test:
            test_case = values.unsqueeze(0).to(self.device)

            if self.USE_MACKAY_APPROXIMATION:
                prob = model.predict_probability(test_case).cpu().item()
            else:
                with torch.no_grad(), gpytorch.settings.fast_pred_var():
                    pred = likelihood(model(test_case))
                    mean = pred.mean.item()
                    var = pred.variance.item()
                    pdf_1 = self.get_gaussian_probability_density(1, mean, var)
                    pdf_0 = self.get_gaussian_probability_density(0, mean, var)
                    prob = pdf_1 / (pdf_1 + pdf_0 + 1e-12)

            Y_prob.append(prob)
            Y_pred.append(round(prob))

        test_time = time.time() - test_time

        evaluator = ModelEvaluator(None, None)
        evaluator.inference_time = test_time
        evaluator.compute_performance(Y_true, Y_pred, Y_prob)

        print(f"Training Time = {training_time:.4f} secs.")
        print(f"Test Time = {test_time:.4f} secs.")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("USAGE: gpytorch_GPR.py [train_file.csv] [test_file.csv]")
        print("EXAMPLE> gpytorch_GPR.py ./data/fraud_train.csv ./data/fraud_test.csv")
        exit(0)
    datafile_train = sys.argv[1]
    datafile_test = sys.argv[2]
    GPR(datafile_train, datafile_test)