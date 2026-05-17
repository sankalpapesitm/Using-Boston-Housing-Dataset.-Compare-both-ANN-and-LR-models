"""
Regression Deep Learning Case Study: Boston housing price

In this project tutorial we will discover how to develop and evaluate neural network models
using Keras for a regression problem. This project covers the following aspects:

1. How to load a CSV dataset and make it available to Keras.
2. How to create a neural network model with Keras for a regression problem.
3. How to use scikit-learn with Keras to evaluate models using cross validation.
4. How to perform data preparation in order to improve skill with Keras models.
5. How to tune the network topology of models with Keras.

For this project we investigate the Boston House Price dataset. Each record describes 
a Boston suburb or town. The data was drawn from the Boston Standard Metropolitan 
Statistical Area (SMSA) in 1970.

Dataset attributes:
1. CRIM: per capita crime rate by town
2. ZN: proportion of residential land zoned for lots over 25,000 sq.ft.
3. INDUS: proportion of non-retail business acres per town
4. CHAS: Charles River dummy variable (= 1 if tract bounds river; 0 otherwise)
5. NOX: nitric oxides concentration (parts per 10 million)
6. RM: average number of rooms per dwelling
7. AGE: proportion of owner-occupied units built prior to 1940
8. DIS: weighted distances to five Boston employment centers
9. RAD: index of accessibility to radial highways
10. TAX: full-value property-tax rate per $10,000
11. PTRATIO: pupil-teacher ratio by town
12. B: $1000(Bk - 0.63)^2 where Bk is the proportion of blacks by town
13. LSTAT: % lower status of the population
14. MEDV: Median value of owner-occupied homes in $1000s

Reasonable performance for models evaluated using Mean Squared Error (MSE) are around 
20 in squared thousands of dollars (or $4,500 if you take the square root).
"""

# ============================================================================
# LOAD LIBRARIES
# ============================================================================

# numpy
import numpy as np

# pandas
import pandas as pd

# keras library
from keras.models import Sequential
from keras.layers import Dense
from keras.wrappers.scikit_learn import KerasRegressor

# scikit functions
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# ============================================================================
# LOAD THE DATASET
# ============================================================================
dataframe = pd.read_csv("housing.csv", delim_whitespace=True, header=None)
dataset = dataframe.values
# split into input (X) and output (Y) variables
X = dataset[:,0:13]
Y = dataset[:,13]

# ============================================================================
# DEVELOP A BASELINE NEURAL NETWORK MODEL
# ============================================================================
print("="*70)
print("BASELINE NEURAL NETWORK MODEL")
print("="*70)

# Define base model
def baseline_model():
    """
    Create a simple baseline neural network model with:
    - Single fully connected hidden layer
    - Number of neurons = number of input attributes (13)
    - Rectifier activation function for hidden layer
    - No activation function for output layer (regression)
    - ADAM optimization algorithm
    - Mean squared error loss function
    """
    model = Sequential()
    model.add(Dense(13, input_dim=13, activation='relu', kernel_initializer='normal'))
    model.add(Dense(1, kernel_initializer='normal'))
    # Compile model
    model.compile(loss='mean_squared_error', optimizer='adam')
    return model

# Fix random seed for reproducibility
seed = 7
np.random.seed(seed)

# Evaluate model with standardized dataset
estimator = KerasRegressor(build_fn=baseline_model, epochs=50, batch_size=5, verbose=0)

# Evaluate using 10-fold cross validation
kfold = KFold(n_splits=10, random_state=seed)
results = cross_val_score(estimator, X, Y, cv=kfold)
print("Baseline: %.2f (%.2f) MSE" % (results.mean(), results.std()))

# ============================================================================
# LIFT PERFORMANCE BY STANDARDIZING THE DATASET
# ============================================================================
print("\n" + "="*70)
print("STANDARDIZED DATASET")
print("="*70)

# Evaluate baseline model with standardized dataset
np.random.seed(seed)
estimators = []
estimators.append(('standardize', StandardScaler()))
estimators.append(('mlp', KerasRegressor(build_fn=baseline_model, epochs=50, batch_size=5, verbose=0)))
pipeline = Pipeline(estimators)
kfold = KFold(n_splits=10, random_state=seed)
results = cross_val_score(pipeline, X, Y, cv=kfold)
print("Standardized: %.2f (%.2f) MSE" % (results.mean(), results.std()))

# ============================================================================
# TUNE THE NEURAL NETWORK TOPOLOGY
# ============================================================================
print("\n" + "="*70)
print("TUNE NEURAL NETWORK TOPOLOGY")
print("="*70)

# ============================================================================
# EVALUATE A DEEPER NETWORK TOPOLOGY
# ============================================================================
print("\nDeeper Network Topology: 13 inputs -> [13 -> 6] -> 1 output")

def larger_model():
    """
    Create a deeper neural network model with:
    - Two hidden layers
    - First layer: 13 neurons
    - Second layer: 6 neurons
    - Rectifier activation for hidden layers
    - No activation function for output layer
    """
    model = Sequential()
    model.add(Dense(13, input_dim=13, activation='relu', kernel_initializer='normal'))
    model.add(Dense(6, activation='relu', kernel_initializer='normal'))
    model.add(Dense(1, kernel_initializer='normal'))
    # Compile model
    model.compile(loss='mean_squared_error', optimizer='adam')
    return model

# Fix random seed for reproducibility
seed = 7
np.random.seed(seed)

# Evaluate model with standardized dataset
estimators = []
estimators.append(('standardize', StandardScaler()))
estimators.append(('mlp', KerasRegressor(build_fn=larger_model, epochs=50, batch_size=5, verbose=0)))
pipeline = Pipeline(estimators)
kfold = KFold(n_splits=10, random_state=seed)
results = cross_val_score(pipeline, X, Y, cv=kfold)
print("Larger: %.2f (%.2f) MSE" % (results.mean(), results.std()))

# ============================================================================
# EVALUATE A WIDER NETWORK TOPOLOGY
# ============================================================================
print("\nWider Network Topology: 13 inputs -> [20] -> 1 output")

def wider_model():
    """
    Create a wider neural network model with:
    - Single hidden layer
    - Hidden layer: 20 neurons (doubled from baseline of 13)
    - Rectifier activation for hidden layer
    - No activation function for output layer
    """
    model = Sequential()
    model.add(Dense(20, input_dim=13, activation='relu', kernel_initializer='normal'))
    model.add(Dense(1, kernel_initializer='normal'))
    # Compile model
    model.compile(loss='mean_squared_error', optimizer='adam')
    return model

# Fix random seed for reproducibility
seed = 7
np.random.seed(seed)

# Evaluate model with standardized dataset
estimators = []
estimators.append(('standardize', StandardScaler()))
estimators.append(('mlp', KerasRegressor(build_fn=wider_model, epochs=50, batch_size=5, verbose=0)))
pipeline = Pipeline(estimators)
kfold = KFold(n_splits=10, random_state=seed)
results = cross_val_score(pipeline, X, Y, cv=kfold)
print("Wider: %.2f (%.2f) MSE" % (results.mean(), results.std()))

# ============================================================================
# SUMMARY AND EXTENSIONS
# ============================================================================
print("\n" + "="*70)
print("SUMMARY")
print("="*70)
print("""
In this tutorial we discovered how to develop and evaluate neural network models
using Keras for a regression problem.

Key findings:
1. Standardizing the dataset improves model performance
2. Network topology significantly affects performance
3. Deeper networks don't always outperform wider networks
4. Empirical testing is essential when developing neural networks

Extensions to explore:
1. Data Transforms - Normalization of features (between 0 and 1) could be 
   experimented to see if there is improvement with different neural networks.
   
2. Hyperparameters Grid Search - Exploring how the number of epochs, k-folds, 
   or batch size for instance would affect the results.
   
3. Deeper and/or Wider Networks - See if there is real improvement in terms 
   of accuracy without sacrificing computational power.
""")
