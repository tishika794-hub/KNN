# K-Nearest Neighbors (KNN) - Social Network Ads

This project implements the K-Nearest Neighbors (KNN) machine learning algorithm to predict whether a user will purchase a product based on their Age and Estimated Salary.

## Dataset
The dataset `Social_Network_Ads.csv` contains information about users, including:
- **Age:** The age of the user.
- **EstimatedSalary:** The estimated salary of the user.
- **Purchased:** A binary target variable (0 = Not Purchased, 1 = Purchased) indicating whether they bought the product after seeing the ad.

## Project Structure
- `KNN_Project.ipynb`: The main Jupyter Notebook containing data preprocessing, model training, and evaluation.
- `code.py`: A Python script containing the initial structure of the code (deprecated in favor of the Jupyter notebook).
- `Social_Network_Ads.csv`: The dataset used for training and testing.
- `README.md`: Project documentation.

## Setup and Installation
1. Make sure you have Python installed.
2. Install the required libraries using pip:
   ```bash
   pip install pandas numpy matplotlib scikit-learn seaborn jupyter
   ```
3. Open the Jupyter Notebook:
   ```bash
   jupyter notebook KNN_Project.ipynb
   ```

## Model Pipeline
1. **Data Loading:** The CSV file is loaded into a Pandas DataFrame.
2. **Preprocessing:** 
   - Features (`Age`, `EstimatedSalary`) and target (`Purchased`) are separated.
   - The data is split into training (75%) and testing (25%) sets.
   - Features are scaled using `StandardScaler` to ensure distance calculations in KNN are not biased.
3. **Training:** The optimal `k` is determined by the square root of the training set size, and a `KNeighborsClassifier` is trained.
4. **Evaluation:** The model is evaluated using Accuracy Score and a Confusion Matrix on the unseen test data.

## Results
The model's performance on the test data is demonstrated through accuracy and the confusion matrix in the Jupyter Notebook. Scaling the features properly resulted in an optimal predictive model for this dataset.
