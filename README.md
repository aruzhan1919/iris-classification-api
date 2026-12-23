# Iris classification API

Can a trained classifier return a species name and ID from four flower measurements?

## Data and approach

Both notebooks use the Iris dataset bundled with scikit-learn. [Training](notebooks/ml_training.ipynb) saves a baseline forest. The [tuning notebook](notebooks/ml_task1.ipynb) uses a parameter grid, a confusion matrix and five-fold evaluation.

## Results

The tuned forest classified 30 of 30 held-out examples correctly in the saved run. Mean five-fold accuracy on the full dataset was 96.7%. The API loads a separate baseline artifact by default when prepared as below.

## Run locally

Use a clean Python 3.12 environment. The existing dependency files omit training packages. This local setup uses the imports directly.

```bash
python -m pip install fastapi uvicorn numpy scikit-learn joblib jupyterlab
python -m jupyterlab notebooks/ml_training.ipynb
```

Run through the cell that saves `../models/iris_model.pkl` from the notebook directory. Skip the later `sys.executables` typo. From the repository root, copy your locally trained artifact to the path expected by `main.py`.

```bash
cp models/iris_model.pkl notebooks/iris_model.pkl
python -m uvicorn main:app --reload
```

Open http://127.0.0.1:8000/docs and try `POST /predict` with this JSON.

```json
{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}
```
