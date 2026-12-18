# secom-test-reduction

How few of SECOM's 590 fab measurements can you keep and still catch about as many failures as a model that uses all of them?

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data

Download the zip from the UCI SECOM page (https://archive.ics.uci.edu/dataset/179/secom).
Put `secom.data` and `secom_labels.data` in `data/raw/`. The `data/` folder is gitignored.

## Run the tests

```bash
pytest
```
