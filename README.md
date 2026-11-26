# Epilepsy Type Classification Using Classical Machine Learning

## Project Overview

Epilepsy is a neurological disorder characterised by recurrent seizures arising from abnormal neuronal activity. Accurate classification of epilepsy types is important for understanding seizure characteristics and supporting clinical assessment.

This project explores the application of classical machine-learning algorithms to classify epilepsy types using demographic information and clinical descriptions extracted from published case reports.

The study evaluates whether clinical text representations, combined with demographic features, can distinguish between four epilepsy categories:

- Focal epilepsy
- Generalised epilepsy
- Combined focal and generalised epilepsy
- Unknown epilepsy type

**This is an exploratory research project and is not intended for clinical diagnosis.**

## Objectives

1. Investigate the use of clinical text and demographic information for epilepsy-type classification.
2. Perform exploratory data analysis and preprocess clinical and demographic variables.
3. Apply TF-IDF to convert clinical descriptions into numerical representations.
4. Develop and compare classical machine-learning classification models.
5. Evaluate model performance using metrics appropriate for an imbalanced multiclass dataset.
6. Examine the limitations of clinical text-based classification.

## Dataset

**Dataset:** EpiBench 2026 – Epilepsy Type Classification

**Source:** [Hugging Face – EpiBench 2026](https://huggingface.co/datasets/NeurIPS-1899-ED-2026/EpiBench-NeurIPS2026)

**Configuration:** `epilepsy_type`

**Licence:** CC BY-NC-SA 4.0

The dataset is derived from published clinical case reports. The original dataset contained 23,548 records and 54 columns.

Following data cleaning, removal of records belonging to conflicting patient-publication groups, and consolidation of repeated records, the final modelling dataset contained **12,484 observations**.

### Selected Features

| Feature | Description |
|---|---|
| Age | Patient age |
| Sex | Patient sex as recorded in the source |
| Demographics notes | Additional demographic information |
| Semiology text | Clinical description of seizure manifestations |
| MRI report text | MRI-related clinical descriptions |
| EEG report text | EEG-related clinical descriptions |

**Target variable:** `epilepsy_type_label`

The target contains four categories: Focal, Generalised, Combined Focal and Generalised, and Unknown.

## Methodology

### 1. Data Cleaning and Preparation

- Examined missing values and class distribution.
- Identified repeated patient records within publications.
- Removed 355 records belonging to groups with conflicting epilepsy labels.
- Consolidated repeated patient-publication records into a single observation.
- Standardised demographic variables, including age and sex.
- Examined the availability and length of clinical text fields.

### 2. Exploratory Data Analysis

Exploratory analysis was performed to investigate:

- Epilepsy-type distribution.
- Missingness across selected features.
- Age distribution.
- Sex distribution.
- Availability of clinical descriptions across epilepsy categories.

### 3. Feature Engineering

Clinical text from demographic notes, semiology descriptions, MRI reports, and EEG reports was combined and transformed using **Term Frequency–Inverse Document Frequency (TF-IDF)**.

The TF-IDF vectorizer used:

- Maximum features: 5,000
- N-gram range: Unigrams and bigrams
- Minimum document frequency: 2
- Maximum document frequency: 95%

Age was processed using median imputation and standardisation. Sex was processed using most-frequent imputation and one-hot encoding.

### 4. Data Splitting and Leakage Prevention

A publication-grouped 80:20 train-test split was implemented using `pmc_id` as the grouping variable.

This ensured that records originating from the same publication did not appear in both training and test sets.

A separate publication-grouped validation split was also created from the training data for model selection.

### 5. Machine-Learning Algorithms

Three classical machine-learning algorithms were evaluated:

1. **Logistic Regression** – multiclass classification using a linear decision function.
2. **Linear Support Vector Machine (SVM)** – classification using a linear decision boundary.
3. **Multinomial Naive Bayes** – probabilistic classification using word-frequency representations.

No deep-learning models were used.

### 6. Experimental Design

Two main experiments were conducted:

- **Experiment 1 – Algorithm comparison:** Logistic Regression, Linear SVM, and Multinomial Naive Bayes were compared.
- **Experiment 2 – Feature ablation:** Logistic Regression was evaluated using text-only features and text combined with age and sex.

Macro-F1 was selected as the primary model-selection metric because of the imbalanced distribution of epilepsy categories.

## Results

### Validation Performance

| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| Logistic Regression | 0.7061 | **0.5791** | 0.7288 |
| Linear SVM | 0.7416 | 0.5597 | **0.7416** |
| Multinomial Naive Bayes | **0.7628** | 0.4267 | 0.7106 |

Logistic Regression was selected based on its highest validation macro-F1 score.

### Final Test Performance

| Metric | Score |
|---|---:|
| Accuracy | **74.49%** |
| Macro-F1 | **0.6025** |
| Weighted-F1 | **0.7584** |

### Class-wise Performance

| Epilepsy Category | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Combined Focal and Generalised | 0.34 | 0.39 | 0.36 |
| Focal | 0.88 | 0.82 | 0.85 |
| Generalised | 0.81 | 0.74 | 0.77 |
| Unknown | 0.33 | 0.59 | 0.42 |

The model performed better for focal and generalised epilepsy than for combined and unknown categories. This indicates that distinguishing less frequent or less clearly documented categories remains challenging.

### Feature Ablation

The addition of age and sex to the clinical text features produced only a marginal improvement in the exploratory test comparison:

| Feature Set | Accuracy | Macro-F1 |
|---|---:|---:|
| Text only | 0.7417 | 0.6005 |
| Text + Age + Sex | 0.7449 | 0.6025 |

This suggests that the clinical text features contributed most of the predictive information in the evaluated configuration.

## Limitations

- **Class imbalance:** The dataset contains substantially more focal epilepsy cases than combined and unknown cases.
- **Missing information:** Several clinical and demographic features contain considerable missingness.
- **Publication-based sampling:** Published case reports may not represent the broader epilepsy population.
- **Documentation variability:** Clinical descriptions differ in terminology, detail, and reporting style.
- **Minority-class performance:** Classification performance was weaker for combined and unknown epilepsy.
- **External validation:** The model has not been evaluated on an independent clinical dataset.
- **Potential documentation bias:** Differences in feature availability across target classes may influence model predictions.

The model should therefore be interpreted as an exploratory research tool rather than a clinically validated diagnostic system.

## Repository Structure

epilepsy-type-classification/
│
├── README.md
├── epilepsy_classification.ipynb
│
├── results/
│   ├── final_evaluation_metrics.csv
│   ├── classification_report.csv
│   └── test_predictions.csv
│
├── models/
│   ├── final_logistic_regression.pkl
│   ├── tfidf_vectorizer.pkl
│   └── preprocessor.pkl
│
└── report/
    └── project_report.pdf
```

The dataset itself is not included in this repository. Refer to the original dataset source for access and licensing information.

## Reproducibility

The analysis was implemented in Python using Google Colab.

Key libraries include:

- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SciPy
- Joblib

The trained model and preprocessing objects were saved using Joblib. A reload test confirmed that the saved Logistic Regression model reproduced the original test predictions.

To reproduce the analysis:

1. Open the Jupyter notebook in Google Colab.
2. Install or import the required Python libraries.
3. Access the EpiBench dataset using its Hugging Face dataset source.
4. Execute the notebook cells in sequence.
5. Review the generated evaluation metrics and visualisations.

## AI Usage Declaration

AI assistance was used during the development of this project for programming guidance, troubleshooting, explanation of machine-learning concepts, and assistance with interpreting results.

Dataset selection, execution of the analysis, examination of outputs, and evaluation of the findings were carried out as part of the project workflow. All generated code and interpretations should be reviewed and understood by the project author.

## Conclusion

This project demonstrates the application of classical machine-learning techniques to epilepsy-type classification using demographic information and clinical text. Logistic Regression achieved a final test accuracy of 74.49% and macro-F1 of 0.6025.

Although the results demonstrate the potential of clinical text-based classification, the weaker performance in minority categories highlights the need for improved clinical representation, better handling of missing information, and independent external validation.

The project provides a reproducible foundation for further investigation into machine learning applications in neurological research.

---

**Project Domain:** Machine Learning in Biotechnology and Biological Data Science  
**Application Area:** Computational Neurology and Clinical Text Classification  
**Model Selection:** Logistic Regression  
**Primary Evaluation Metric:** Macro-F1
