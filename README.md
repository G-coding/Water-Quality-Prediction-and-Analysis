# Water Quality Prediction and Analysis

Water quality is something we often take for granted, but knowing whether a sample is suitable for drinking involves looking at several measurements together. This project uses machine learning to explore that problem by analysing water-quality data and predicting whether a sample is labelled as **potable** or **non-potable**.

The project was completed as part of the VOIS AICTE internship. It covers the main stages of a machine learning workflow, from understanding the dataset to training, evaluating, and saving a model.

> **A note about the predictions:** This is an academic machine learning project, not a water-testing system. Its predictions should not be used to decide whether water is safe to drink. Only appropriate laboratory testing and relevant standards can establish that.

## What the project does

The goal is to use nine water-quality measurements to predict the dataset's `Potability` label:

- `0`: Non-potable
- `1`: Potable

Rather than relying on just one measurement, the models consider all nine input features together.

## The dataset

The project uses the `water_potability.csv` dataset, which contains **3,276 water samples** and **10 columns**: nine input features and the target label.

| Feature | What it represents |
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

### A few things noticed during data exploration

Before training any models, I took a closer look at the dataset:

- The `ph`, `Sulfate`, and `Trihalomethanes` columns contained missing values: 491, 781, and 162 respectively.
- There were no duplicate rows.
- The target was not evenly distributed: 1,998 samples were labelled non-potable and 1,278 were labelled potable.

These checks helped shape the preprocessing and evaluation steps that followed.

## How the project was carried out

1. **Loading and understanding the data**  
   I started by checking the dataset's size, column types, missing values, duplicate records, and target distribution.

2. **Exploratory data analysis**  
   I used histograms, a missing-values visualisation, a class-distribution plot, and a correlation heatmap to get a better feel for the data and its patterns.

3. **Splitting the data**  
   The data was divided into 80% training and 20% testing sets. I used stratification so that both sets retained a similar proportion of potable and non-potable samples. The split used `random_state=42`.

4. **Preparing the data**  
   Missing values were filled using the median, and the features were scaled using `StandardScaler`. Both steps were put into a scikit-learn pipeline and fitted on the training data only, keeping information from the test set out of preprocessing.

5. **Training and evaluating models**  
   I trained three classifiers: Logistic Regression, Decision Tree, and Random Forest. Their performance was compared using accuracy, precision, recall, F1-score, classification reports, and confusion matrices.

6. **Saving the model**  
   The preprocessing steps and trained Random Forest classifier were saved together using Joblib. I then loaded the saved pipeline and checked that it returned the same result for a sample input.

## Model results

The models were evaluated on the held-out test set of **656 samples**. The precision, recall, and F1-score columns below refer to the **potable class (1)**. Macro F1 gives equal weight to both classes.

| Model | Accuracy | Potable precision | Potable recall | Potable F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 60.98% | 0.00 | 0.00 | 0.00 | 0.379 |
| Decision Tree | 59.45% | 0.48 | 0.46 | 0.47 | 0.571 |
| Random Forest | **66.31%** | **0.626** | 0.340 | 0.441 | **0.600** |

### What do these results tell us?

Random Forest came out on top for test accuracy and macro F1. However, that does not mean it was best at identifying every potable sample. The Decision Tree actually had better recall for the potable class.

Logistic Regression had a particularly poor result: it classified every test sample as non-potable and failed to identify any potable samples. Random Forest performed better overall, but it still missed a considerable number of potable samples.

This is an important reminder that accuracy on its own does not tell the whole story. The choice of metric matters, especially when the cost of a false prediction could be significant.

These results apply to this dataset and this particular train-test split. They should not be taken as evidence of real-world water-safety performance.

## Which features mattered most to the Random Forest?

The fitted Random Forest assigned the following feature-importance values:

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

pH and Sulfate had the highest importance values in this model, although the values were fairly close across all nine features. These scores describe how the fitted Random Forest used the features for prediction. They do not show that a feature causes potability, or that a particular measurement is safe or unsafe.

## Trying the saved model

To check the saved pipeline, I passed it a sample containing the following measurements:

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

The model returned:

**Prediction: Non-potable**

- Estimated probability of non-potable: **74.99%**
- Estimated probability of potable: **25.01%**

These percentages are estimates produced by the model. They are not measured probabilities of health risk and cannot replace a proper water-quality test.

## Repository contents

| File | What you'll find in it |
|---|---|
| `Water_Quality_Prediction_and_Analysis.ipynb` | The notebook with data exploration, preprocessing, model training, evaluation, and the sample prediction |
| `water_potability.csv` | The dataset used for the project |
| `water_quality_prediction_model.pkl` | The saved scikit-learn pipeline, including preprocessing and the trained Random Forest classifier |
| `README.md` | Project overview, methodology, results, and instructions |

## Run it on your machine

You'll need Python and the libraries used in the notebook.

1. Clone the repository:

   ```bash
   git clone https://github.com/G-coding/Water-Quality-Prediction-and-Analysis.git
   cd Water-Quality-Prediction-and-Analysis
   ```

2. Install the required libraries:

   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn joblib jupyter
   ```

3. Start Jupyter Notebook:

   ```bash
   jupyter notebook Water_Quality_Prediction_and_Analysis.ipynb
   ```

Run the notebook cells in order. To load the saved model in a Python script:

```python
import joblib

model = joblib.load("water_quality_prediction_model.pkl")
prediction = model.predict(sample_data)
probabilities = model.predict_proba(sample_data)
```

Here, `sample_data` should be a pandas DataFrame containing the nine input features, using the same column names as the training data.

## Limitations and what could come next

This project is a starting point, and there is room to improve it.

A few limitations are worth keeping in mind:

- The dataset contains missing values and a moderately imbalanced target.
- The models did not perform equally well across the two classes.
- The results come from one stratified train-test split. More validation would be needed to understand how consistently the models perform.
- The dataset labels and model predictions are not a substitute for laboratory testing or drinking-water standards.

Some useful next steps would be to try cross-validation and more systematic hyperparameter tuning, explore ways to improve potable-class recall, compare additional models, and test the approach on independent water-quality data. A small application or API could also make it easier to submit measurements and view predictions, provided the limitations are made clear.

## Final note

This project was built to practise the end-to-end machine learning process: exploring real data, preparing it carefully, comparing models, understanding evaluation metrics, and saving a usable pipeline. The results are useful for learning, but **the model should never be used on its own to decide whether water is safe for consumption**.