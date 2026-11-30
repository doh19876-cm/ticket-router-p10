# IT Helpdesk Ticket Router (Project 10)

Python version: 3.11

Run all commands from the root of this repository (the `code` folder of the submission).

## Installation

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the application

```bash
streamlit run starter/app.py
```

## Reproduce the tables and figures in the report

```bash
python scripts/run_experiment.py --seed 42
```

The results are written to the `results/` folder.

## Notes

The system runs fully offline: no LLM API is called, and no pre-trained model file is included. Models are trained from `data/train.csv` when the application starts.

GitHub repository: https://github.com/doh19876-cm/ticket-router-p10
