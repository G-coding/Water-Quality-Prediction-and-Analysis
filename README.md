# Water Quality Prediction and Analysis

A machine learning classification project that analyses water-quality measurements and predicts whether a water sample is labelled as potable or non-potable.

> **Important:** This is an educational prediction project based on a supplied dataset. A model prediction is not a laboratory test, regulatory assessment, or confirmation that water is safe to drink.

## Project overview

The project explores nine water-quality attributes and builds classification models to predict the dataset's **Potability** label:

- `0`: Non-potable
- `1`: Potable

The work follows a machine learning workflow covering data inspection, exploratory data analysis, preprocessing, model training, evaluation, comparison, and saving a reusable model pipeline.

## Dataset

The dataset file is `water_potability.csv`.

It contains **3,276 rows** and **10 columns**: nine input features and one target column.

| Feature | Description |
|---|---|
| `ph` | pH value |
| `Hardness` | Water hardness |
| `Solids` | Total dissolved solids |
| `Chloramines` | Chloramines concentration |
| `Sulfate` | Sulfate concentration |
| `Conductivity` | Electrical conductivity |
| `Organic_carbon` | Organic carbon concentration |
| `Trihalomethanes` | Trihalomethanes concentration |
| `Turbidity` | Turbidity |
| `Potability` | Target label (0 or 1) |

### Initial data observations

- Missing values were present in `ph` (491), `Sulfate` (781), and `Trihalomethanes` (162).
- No duplicate rows were found.
- The target classes were moderately imbalanced: 1,998 non-potable samples and 1,278 potable samples.

## Workflow

1. **Data loading and inspection**  
   Checked the dataset shape, column types, missing values, duplicate rows, and target distribution.

2. **Exploratory data analysis (EDA)**  
   Used class-distribution plots, feature histograms, a missing-value visualisation, and a correlation heatmap to understand the data.

3. **Train-test split**  
   Split the data into 80% training and 20% testing sets using stratification to preserve the target-class proportions. The split used `random_state=42`.

4. **Preprocessing**  
   Used a scikit-learn pipeline with median imputation and standard scaling. The preprocessing steps were fitted on the training data to avoid using information from the test set during fitting.

5. **Model training and evaluation**  
   Trained Logistic Regression, Decision Tree, and Random Forest classifiers. Evaluated the models using accuracy, precision, recall, F1-score, classification reports, and confusion matrices.

6. **Model saving and reload check**  
   Saved the preprocessing-and-classification pipeline with Joblib, then loaded it again and checked that it produced the same prediction for a sample input.

## Models and results

The following results were obtained on the held-out test set (656 samples). Precision, recall, and F1-score below refer to the **potable class (1)**. Macro F1 is the unweighted average across both classes.

| Model | Accuracy | Potable precision | Potable recall | Potable F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 60.98% | 0.00 | 0.00 | 0.00 | 0.379 |
| Decision Tree | 59.45% | 0.48 | 0.46 | 0.47 | 0.571 |
| Random Forest | **66.31%** | **0.626** | 0.340 | 0.441 | **0.600** |

### Interpretation

- Random Forest achieved the highest test accuracy and macro F1 among the three models.
- Decision Tree achieved higher recall for the potable class than Random Forest in this experiment.
- Logistic Regression predicted every test sample as non-potable, so it failed to identify potable samples.
- Random Forest still missed a substantial number of potable samples. Accuracy alone is therefore not enough to judge the model, especially when false negatives matter.

These results describe this dataset and this train-test split; they do not establish real-world water safety performance.

## Random Forest feature importance

The fitted Random Forest reported the following feature importances:

| Feature | Importance |
|---|---:|
| pH | 0.1339 |
| Sulfate | 0.1283 |
| Hardness | 0.1211 |
| Chloramines | 0.1169 |
| Solids | 0.1126 |
| Conductivity | 0.0990 |
| Turbidity | 0.0975 |
| Organic carbon | 0.0973 |
| Trihalomethanes | 0.0933 |

The importance values are model-specific measures of how the features contributed to the fitted Random Forest. They do not show causation or prove that any individual measurement is safe or unsafe.

## Example prediction

A sample reading was passed through the saved model pipeline:

| Feature | Value |
|---|---:|
| pH | 7.2 |
| Hardness | 200 |
| Solids | 15000 |
| Chloramines | 7 |
| Sulfate | 330 |
| Conductivity | 400 |
| Organic carbon | 14 |
| Trihalomethanes | 65 |
| Turbidity | 3.5 |

**Model output:** Non-potable

- Estimated probability of non-potable: **74.99%**
- Estimated probability of potable: **25.01%**

These are model probability estimates, not measured probabilities of health risk or a substitute for certified water testing.

## Repository contents

| File | Purpose |
|---|---|
| `Water_Quality_Prediction_and_Analysis.ipynb` | Notebook containing data analysis, preprocessing, model training, evaluation, and example prediction |
| `water_potability.csv` | Dataset used in the notebook |
| `water_quality_prediction_model.pkl` | Saved scikit-learn pipeline, including preprocessing and the trained Random Forest classifier |
| `README.md` | Project documentation |

## Run the project

1. Clone this repository:
   ```bash
   git clone https://github.com/G-coding/Water-Quality-Prediction-and-Analysis.git
   cd Water-Quality-Prediction-and-Analysis
   ```

2. Install the Python libraries used by the notebook:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn joblib jupyter
   ```

3. Open the notebook:
   ```bash
   jupyter notebook Water_Quality_Prediction_and_Analysis.ipynb
   ```

Run the notebook cells in order. The saved model can be loaded in Python with:

```python
import joblib

model = joblib.load("water_quality_prediction_model.pkl")
prediction = model.predict(sample_data)
probabilities = model.predict_proba(sample_data)
```

Here, `sample_data` should be a pandas DataFrame containing the nine input features with the same column names used by the training notebook.

## Limitations and future scope

### Current limitations

- The dataset has missing values and a moderately imbalanced target.
- The model's performance is limited and varies by evaluation metric.
- The experiment uses a single stratified train-test split; further validation is needed to assess stability and generalisation.
- The dataset labels and model outputs are not a replacement for laboratory analysis or applicable drinking-water standards.

### Possible future improvements

- Use cross-validation and systematic hyperparameter tuning.
- Investigate class-imbalance strategies and decision-threshold selection, with particular attention to potable-class recall.
- Evaluate additional models and calibration methods.
- Validate predictions on independent, representative water-quality data.
- Build an application or API for submitting measurements and viewing model outputs, while clearly communicating the model's limitations.

## Disclaimer

This project is developed for academic and learning purposes. It predicts labels from the supplied dataset and must not be used on its own to decide whether water is safe for consumption. Actual potability should be determined through appropriate laboratory testing and relevant public-health standards.
