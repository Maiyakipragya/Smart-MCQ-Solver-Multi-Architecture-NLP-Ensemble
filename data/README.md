# Data

This project uses the dataset from the Kaggle competition
"Smart MCQ Solver Challenge":
https://www.kaggle.com/competitions/smart-mcq-solver-challenge

Raw data files (`train.csv`, `test.csv`, `sample_submission.csv`) are not
committed to this repository — they are downloaded automatically inside
the Kaggle notebook environment via the competition's attached dataset
(`/kaggle/input/`), and are also available directly from the competition's
Data tab for anyone with access.

## Columns
- `id` — unique identifier for each question
- `prompt` — the question or problem statement
- `A, B, C, D, E` — the five possible answer choices
- `answer` — the correct answer label (train only)

## Size
- `train.csv`: 2000 rows
- `test.csv`: 500 rows
