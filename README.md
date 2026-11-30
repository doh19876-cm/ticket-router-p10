
# IT Helpdesk Ticket Router (Project 10)

Python version: 3.11

Run all commands from the root of this repository (the `code` folder of the submission).

## Installation

### Windows (PowerShell)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

### Windows (Command Prompt)

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
```

### macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Ubuntu or Debian, install Python first if needed: `sudo apt install python3.11 python3.11-venv`.

## Run the application

The command is the same on every system:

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
