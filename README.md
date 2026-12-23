# Advanced AI: Probabilistic Model Comparison

This repository contains coursework assets for comparing three probabilistic AI approaches:

1. Discrete Bayesian networks
2. Gaussian Bayesian networks
3. Gaussian process regression

The uploaded files include Python source code, datasets, configuration files, plots, and trained or generated output artifacts. The source code and datasets are currently stored in two RAR archives and one ZIP archive.

## Repository contents

| File or directory | Description |
| --- | --- |
| `gaussian bayesian network.rar` | Gaussian Bayesian network implementation, datasets, configuration files, and support modules |
| `gaussian process.rar` | Gaussian process implementation, datasets, plots, and support modules |
| `aai_datasets-assessment_item1.zip` | CSV datasets containing heart-disease and synthetic-fraud data |
| `discrete bayesian network` | Placeholder or empty file for the discrete Bayesian network material |

## Model areas

### Discrete Bayesian networks

The repository does not currently include extracted Python source for this model. The `discrete bayesian network` item is empty and should not be treated as a runnable implementation.

### Gaussian Bayesian networks

The `gaussian bayesian network.rar` archive contains Python modules for:

- Bayesian-network data reading
- Bayesian-network inference
- Bayesian-network utility functions
- Conditional-independence testing
- Structure learning
- Model evaluation
- PDF report generation

Its data includes heart-disease and fraud-detection datasets, with both original and preprocessed variants.

### Gaussian processes

The `gaussian process.rar` archive contains Python modules for:

- Gaussian-process regression with GPyTorch
- Data reading and splitting
- RBF kernel examples
- Model evaluation
- PDF report generation

The archive also contains RBF kernel plots and train/test datasets.

## Dataset overview

The ZIP archive contains:

- `heart.csv` - a 38 KB heart-disease dataset
- `synthetic_fraud_dataset.csv` - a synthetic fraud-detection dataset

Additional datasets are included in the RAR archives, including train/test splits and encoded versions of the fraud and heart datasets.

## Getting started

### 1. Extract the archives

For a standard archive utility, run:

```bash
unzip aai_datasets-assessment_item1.zip
7z x "gaussian bayesian network.rar"
7z x "gaussian process.rar"
```

On Debian or Ubuntu, `7z` can be installed with:

```bash
sudo apt update
sudo apt install p7zip-full
```

Extraction creates directories named `aai-workshop-w4 (1)` and `aai-workshop-w5(1)`, corresponding to the Gaussian Bayesian network and Gaussian process workspaces.

### 2. Review dependencies

The archived workspaces contain Python files. A requirements file is not included in the repository, so dependencies must be identified from the scripts before running them. Common dependencies indicated by filenames and imports include NumPy, pandas, scikit-learn, matplotlib, GPyTorch, PyTorch, and report-generation libraries.

Create a virtual environment before installing anything:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install the dependencies required by the extracted script you intend to run.

### 3. Run an extracted workspace

After extraction, change into the relevant folder and inspect its Python entry points:

```bash
cd "aai-workshop-w5(1)"
ls
python3 KernelRBF-Example-MiniToyData.py
```

The exact runnable script and required arguments can vary between modules. Check each script's imports and `main` section before execution.

## Evaluation approach

The archived projects appear to cover probabilistic inference and prediction tasks on heart-disease and fraud-detection data. The repository does not yet provide a single end-to-end script or a consolidated results table, so the model comparison should be treated as coursework artifacts rather than a reproducible benchmark.

For a complete comparison, record for each model:

- Dataset used
- Train/test split
- Preprocessing steps
- Evaluation metrics
- Computational setup
- Results and limitations

## Reproducibility notes

- RAR and ZIP archives preserve the original workshop layout.
- Generated `.pkl`, `.pyc`, and report-related files are included in some archives.
- Preprocessed datasets and train/test splits may differ from the original CSV files.
- Relative file paths inside extracted scripts may assume that each script is run from the workshop directory.
- No automated test suite, dependency lockfile, or complete benchmark command is currently included.

## Contributing

Contributions are welcome. Useful improvements include:

- Extracting source code into readable repository folders
- Adding a `requirements.txt` or `pyproject.toml`
- Replacing the empty discrete-Bayesian-network placeholder with runnable source
- Adding one reproducible entry-point script
- Adding tests and a consolidated evaluation table
