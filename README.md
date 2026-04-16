# Dog-Human Social Play Bioacoustic Dataset & Analysis

This repository contains a Python notebook for feature extraction and classification analysis.

## 💻 Analysis Notebook

The included Jupyter Notebook (`database_analysis.ipynb`) processes the raw `.wav` files and tabular annotation data to classify the dog sounds. 

**Key Steps:**
1. **Feature Extraction**: Uses `pyAudioAnalysis` to extract 137 short-term audio features from the sound segments based on their timestamp annotations.
2. **Data Cleaning**: Handles missing values, removes ambiguous labels, and calculates segment durations.
3. **Classification**: 
   * Prepares the data for a Linear Support Vector Classifier (`LinearSVC`).
   * Evaluates the model using GroupKFold cross-validation (grouping by participant ID to prevent data leakage).
   * Generates evaluation metrics (Accuracy, Balanced Accuracy, F1-Score) and a per-class confusion matrix to demonstrate that the sound categories exhibit above-chance, generalizable acoustic differences.

## 🛠️ Requirements & Dependencies

To run the analysis notebook, you will need Python installed along with the following libraries:
* `pandas`
* `numpy`
* `matplotlib`
* `scikit-learn`
* `scipy`
* `pyAudioAnalysis`
