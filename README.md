# Password-Spray Detection

Experimental pipeline for evaluating simulated password-spray
campaigns using temporal and behavioral features.

## Project status

This repository contains research code and experimental results
developed for a thesis and scientific article.

The current development dataset was generated using synthetic
campaigns. A subsequent audit found that some attack events used
templates from background records dated after the simulated attack.
The effect on model performance has not yet been established.

A corrected campaign-generation procedure and a new evaluation
are pending. Current results should therefore be interpreted as
exploratory and not as a production validation.

## Data

The original authentication dataset is not included in this
repository. It is publicly available from Zenodo:

https://doi.org/10.5281/zenodo.6782156

The dataset originates from the same source used throughout the
experiments. The reserved evaluation is not an external validation.

## Models and evaluation

The exploratory pipeline includes XGBoost, Random Forest, logistic
regression, Isolation Forest, and a temporal rule.

The project evaluates event-level metrics and detection of simulated
campaigns under different timing and source conditions.

## Microsoft Entra ID

The experiments do not use production Microsoft Entra ID logs and
do not compare directly with its native detection mechanisms.
Integration with Azure, Microsoft Entra ID, and Microsoft Sentinel
is future work.

## Reproducibility

Dependencies are listed in `requirements.txt`. Some scripts may
contain paths specific to the original development environment.
These paths must be reviewed before running the pipeline elsewhere.

Do not execute the original data-generation or evaluation scripts
over existing outputs without first reviewing their input and output
paths.