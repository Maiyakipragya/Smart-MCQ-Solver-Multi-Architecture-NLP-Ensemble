# Smart MCQ Solver — DL & GenAI Project

Name: Pragya Medhatiya
ID: 25f1000347

## Repository Structure
```
project/
├── notebooks/       - training/inference/EDA notebooks (milestone-1.ipynb ... milestone-5.ipynb, final notebook)
├── src/             - preprocessing.py, train.py, inference.py
├── reports/         - final project report covering problem statement, methodology, model architecture, training details, evaluation, error analysis, insights, deployment,                        and future work.
├── data/            - dataset info (see data/README.md; raw files not committed, sourced from Kaggle)
├── model/           - saved model files (used by app.py)
├── app.py           - Streamlit deployment app
├── requirements.txt
├── environment.yaml
└── README.md
```

## Setup Instructions

1. Clone the repository:
   ```
   git clone https://github.com/Maiyakipragya/dl-genai-project-26-t2.git
   cd dl-genai-project-26-t2
   ```
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Run preprocessing (loads data, builds datasets/collator):
   ```
   python src/preprocessing.py
   ```
4. Run training (trains all 5 models and logs to Weights & Biases):
   ```
   python src/train.py
   ```
5. Run inference (ensembles the trained models and writes `submission.csv`):
   ```
   python src/inference.py
   ```
6. To try the deployed demo locally:
   ```
   streamlit run app.py
   ```

Note: `src/preprocessing.py`, `src/train.py`, and `src/inference.py` were split from the
final Kaggle notebook (`notebooks/dl-25f1000347-notebook-t22026.ipynb`) for organization;
running the full pipeline end-to-end is most reliably done by executing that notebook on
Kaggle (GPU required for training), since it was the original tested environment.
