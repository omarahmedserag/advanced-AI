# Advanced AI: Probabilistic Model Comparison

This project compares probabilistic machine learning methods on heart-disease and fraud-detection datasets. It contains two main implementations:

- Gaussian Bayesian network
- Gaussian process regression

The repository also preserves the original source archives and extracted datasets.

## Repository Structure

```text
advanced-AI/
├── archives/
│   ├── gaussian bayesian network.rar
│   ├── gaussian process.rar
│   └── aai_datasets-assessment_item1.zip
├── datasets/
│   ├── heart.csv
│   └── synthetic_fraud_dataset.csv
├── models/
│   ├── gaussian-bayesian-network/
│   ├── gaussian-process/
│   └── discrete-bayesian-network/
└── README.md
```

## Implementations

### Gaussian Bayesian Network

Located in `models/gaussian-bayesian-network/`.

This implementation contains:

- Data reading and preprocessing
- Bayesian-network inference
- Conditional-independence tests
- Structure learning
- Model evaluation
- PDF report generation
- Original and encoded datasets

### Gaussian Process

Located in `models/gaussian-process/`.

This implementation contains:

- Gaussian process regression with GPyTorch
- RBF kernel examples
- Data reading and train/test splitting
- Model evaluation
- PDF report generation
- RBF kernel plots

### Discrete Bayesian Network

Located in `models/discrete-bayesian-network/`.

The original repository uploads did not include source code for this implementation. This directory is reserved for future work.

## Datasets

The shared datasets are located in `datasets/`:

- `heart.csv`: heart-disease data
- `synthetic_fraud_dataset.csv`: synthetic fraud-detection data

Additional original, encoded, and train/test datasets are stored in the model directories and source archives.

## Setup

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install the libraries used by the implementations:

```bash
python -m pip install numpy pandas scikit-learn matplotlib seaborn torch gpytorch bnlearn
```

Individual scripts may require additional libraries.

## Running the Project

Run scripts from their model directory because some scripts use relative file paths.

Gaussian process example:

```bash
cd models/gaussian-process
python3 KernelRBF-Example-MiniToyData.py
```

Gaussian Bayesian-network scripts:

```bash
cd models/gaussian-bayesian-network
python3 <script-name>.py
```

## Evaluation

The repository includes evaluation utilities and datasets for the implemented models. A unified benchmark command and consolidated results table are not currently included.

For a complete model comparison, document:

- Dataset
- Train/test split
- Preprocessing
- Evaluation metrics
- Computing environment
- Results and limitations

## Notes

- The original RAR and ZIP archives are preserved in `archives/`.
- Extracted model folders retain their original data and configuration files.
- Scripts with relative paths should be run from the relevant model directory.
- Generated reports and bytecode caches are excluded from normal source organization.
