# Machine Learning Project 1

This repository contains the code for the first project of the Machine Learning course of the team _allocca-bombarda-moni_.

## Repository structure
```
.
├── README.md
├── configs/                  # Contains the configurations used for training the model
│   └── best.json             # Default configuration containing the parameters of our best submission
├── data                      # Folder containing dataset
│   └── dataset
│       ├── x_test.csv
│       ├── x_train.csv
│       └── y_train.csv
├── implementations.py        # File containing the functions to be graded
├── outputs                   # Default directory where the submission will be generated
│   └── submission.csv
├── pyproject.toml            # Required for managing the project with uv
├── run.py                    # Script that recreates our best submission
├── src
│   └── mlproject
│       ├── __init__.py
│       ├── cli.py            # CLI app used for dev workflows
│       ├── config.py         # Logic for parsing our json config
│       ├── dataset           # Data processing modules
│       │   ├── constants.py
│       │   ├── models.py
│       │   ├── pipelines.py  # Our data processing pipelines
│       │   └── steps/        # Our single data processing steps
│       ├── io.py             # Read dataset CSV
│       ├── models
│       ├── utils.py
│       └── workflows         # Implementation of the CLI workflows
└── uv.lock                   # Dependencies lock
```

As can be seen, we separated data loading, preprocessing, modeling, and orchestration
in different modules. 

We strived to make our data processing workflow modular so that each of the teammates would be able to 
experiment different ideas without duplicating code. We defined atomic steps in the `mlproject/dataset/steps` folder that we use
that we assembled to build different pipelines in `mlprojects/dataset/pipelines.py`. 
Example of steps are feature standardization or one-hot-encoding.

For a nice developer experience we built a small CLI supporting the following commands:
- `visualize`: for visualizing the data processing pipelines
- `tune`: tune the model hyperparameters with a grid search
- `run`: creating a submission using the pipeline and model defined in a json configuration. 

The CLI is not required for reproducing a submission.

## Reproduce the results
We used [uv](https://github.com/astral-sh/uv) for managing our dependencies and python environment.
However, using it is not necessary for reproducing the submission. 
The script `run.py` will work and generate the submission as long as `numpy` is installed.


1) Install dependencies
Either prepare an environment with `numpy` installed or use `uv sync` to setup one. 
We used python version 3.12.10 and `numpy` version 2.3.4.

2) Place data
- Put `x_train.csv`, `y_train.csv`, and `x_test.csv` under `data/dataset/`.
- First run caches CSVs to `.npy` for faster subsequent runs

3) Run
Just activate the virtual environment and run `python run.py`

The submission CSV file will be placed under `outputs/best.csv`. 
Loading and processing the data as well as training the model takes some time so expect 5-10 minutes in total.