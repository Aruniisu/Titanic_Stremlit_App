
# Titanic Survival Prediction Project

## Overview
This project predicts whether a passenger survived the Titanic disaster using machine learning. 
A Random Forest Classifier is trained on the Titanic dataset, with preprocessing steps applied to handle missing values and categorical variables.

## Dataset
- **Source:** Titanic dataset from Kaggle (via GitHub mirror: https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv)
- **Features Used:** Pclass, Sex, Age, SibSp, Parch, Fare, Embarked
- **Target Variable:** Survived (0 = No, 1 = Yes)

## Steps Performed
1. **Data Cleaning:**
   - Dropped irrelevant columns (`PassengerId`, `Name`, `Ticket`, `Cabin`)
   - Filled missing `Age` values with the median
   - Filled missing `Embarked` values with the mode
   - Mapped categorical values to numeric form (`Sex`, `Embarked`)

2. **Model Training:**
   - Split data into 80% train and 20% test sets
   - Used `RandomForestClassifier` with 100 estimators
   - Evaluated with accuracy score and classification report

3. **Model Saving:**
   - Trained model saved as `model.pkl` using pickle

## Running the Project
1. Install dependencies:
   ```bash
   pip install pandas numpy scikit-learn
   ```
2. Run the training script:
   ```bash
   python train.py
   ```
3. The trained model will be saved as `model.pkl`

## Streamlit App (Optional)
- A Streamlit app can be created to allow users to input passenger data and get predictions.
- Example run command:
   ```bash
   streamlit run app.py
   ```

## Files Included
- `train.py` → Model training script
- `model.pkl` → Trained model
- `titanic_project_report.pdf` → Detailed project report
- `README.md` → This file

## Author
- Developed as part of a machine learning practice project using the Titanic dataset.

