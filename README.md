# Loan Default Prediction

A data mining project that estimates the probability of loan default from 16 borrower and loan attributes. It includes a trained LightGBM model, a local Arabic web interface, and command-line tools for batch prediction, retraining, and evaluation.

[Quick start](#quick-start) · [Results](#results) · [Evaluation report](docs/Report.pdf) · [Training notebook](original/model.ipynb)

> **Educational use only.** The interface displays simulated approval and rejection decisions. The decision threshold was selected on the same test split used for reporting, so the results at that threshold may be optimistic.

## Quick start

On Windows, install 64-bit Python 3.11 with the Python Launcher. Download and extract the repository, then double-click **Start.bat**. The launcher creates a virtual environment, installs the dependencies on the first run, and opens the interface. The trained model is included.

Alternatively, use PowerShell with Git installed.

```powershell
git clone https://github.com/Ahmed200527/Data-mining-project.git
cd Data-mining-project
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Keep the terminal open. If the browser does not open automatically, visit the address printed in the terminal. The default is [http://127.0.0.1:8766](http://127.0.0.1:8766). If that port is busy, the app selects another local port. Press **Ctrl+C** to stop the server.

### Try the demo

Select a sample profile, edit any fields, and click **احسب احتمال التعثّر**. The model calculates a new probability each time. A score at or above the saved threshold of approximately **20.61%** produces a simulated rejection.

| Interface preset | CSV profile | Estimated default probability | Demo decision |
| --- | --- | ---: | --- |
| المثال الأول | `good_customer` | 0.52% | Approve |
| المثال الثاني | `bad_customer` | 59.29% | Reject |
| المثال الثالث | `ultra_good_customer` | 0.99% | Approve |

These examples illustrate the interface. Some values fall outside the training ranges. The example CSV contains a fourth row, `very_bad_customer`, with the same inputs as `bad_customer`.

## Prediction and training

Run the following commands from the repository root after setup. The command-line tool reads the model definitions from the first three cells of the original notebook. Keep the notebook and its cell order intact. Jupyter is optional.

| Task | PowerShell command |
| --- | --- |
| Predict the [example rows](examples.csv) | `.\.venv\Scripts\python.exe run.py` |
| Predict a custom CSV | `.\.venv\Scripts\python.exe run.py --csv clients.csv` |
| Evaluate the included model | `.\.venv\Scripts\python.exe run.py --evaluate` |
| Train a new model on CPU | `.\.venv\Scripts\python.exe run.py --train` |
| Predict with the new model | `.\.venv\Scripts\python.exe run.py --retrained` |
| Evaluate the new model | `.\.venv\Scripts\python.exe run.py --retrained --evaluate` |

The web app always loads `loan_model`. Training writes a separate file named `loan_model_retrained`. To use new weights in the interface, stop the server, back up the existing model, place the new file under the name `loan_model`, and restart the app. Only load trusted Joblib files.

### Input format

Use [examples.csv](examples.csv) as a template. Keep all 16 input columns and the English category labels. The optional `Profile` column identifies each row in the output.

| Field | Web interface | CSV |
| --- | --- | --- |
| Debt-to-income ratio of 15% | 15 | `DTIRatio = 0.15` |
| Annual interest rate of 5.5% | 5.5 | `InterestRate = 5.5` |
| Three-year loan | 36 months | `LoanTerm = 36` |
| Co-signer present | نعم | `HasCoSigner = Yes` |

## How the model works

The [dataset](original/loan_data.csv) contains **255,347 applications**, including 29,653 defaults (11.61%). The target is `Default`, where 1 means default and 0 means repayment without default. The pipeline excludes `LoanID`.

1. **Feature engineering** adds the income-to-loan ratio, debt-to-income ratio multiplied by interest rate, monthly principal, and monthly principal relative to monthly income. Monthly principal excludes interest.
2. **Data splitting** uses a stratified 80/20 split with seed 42, yielding 204,277 training rows and 51,070 test rows.
3. **Preprocessing** imputes numeric values with the median and standardizes them. It fills missing categorical values with the most frequent category and applies one-hot encoding.
4. **Training** applies SMOTE within each training fold to reach a minority-to-majority ratio of 0.30. LightGBM uses balanced class weights.
5. **Calibration** uses five-fold sigmoid calibration to estimate default probabilities.
6. **Threshold selection** compares 100 cutoffs from 0.10 to 0.80. The score rewards correct classifications and assigns a larger penalty to missed defaults than to false alarms.

```text
Score = 100 × TN + 50 × TP − 60 × FP − 600 × FN
```

These weights are illustrative assumptions. They do not represent measured financial returns.

## Results

The model achieved **ROC-AUC of 0.7587** and **average precision of 0.3316**. The table treats default as the positive class. The test split contains 5,931 defaults and 45,139 non-defaults.

| Threshold | Accuracy | Precision | Recall | F1 | Defaults detected | False alarms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50.00% | 88.63% | 63.32% | 4.89% | 9.08% | 290 | 168 |
| 20.61% | 82.75% | 32.18% | 43.87% | 37.13% | 2,602 | 5,483 |

Lowering the threshold detected **2,312 additional defaults** and generated **5,315 additional false alarms**. At the selected threshold, 3,329 defaults still went undetected. A future evaluation should choose the cutoff on a validation set and measure performance once on an untouched test set.

[Full classification reports](docs/evaluation.txt) · [Training log](docs/training_log.txt) · [PDF report](docs/Report.pdf)

## Source and reproducibility

The [original project](https://github.com/Ahmed200527/Data-mining-project) supplied the dataset, training notebook, and [original presentation](docs/Original_Presentation.pdf). The presentation credits the original team. This repository includes a locally retrained model, an Arabic interface, a Windows launcher, and a portable evaluation workflow.

The original notebook retains the author's Windows paths. Use [run.py](run.py) for portable execution. The original presentation reports 2.94% for the third demo profile. The retrained model in this repository returns 0.99% for the same inputs.
