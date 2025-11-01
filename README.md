Context
PART A

A communications equipment manufacturing company has a product that is responsible for emitting informative signals. The company wants to build a machine learning model that can help the company predict the equipment’s signal quality using various parameters.
PART B

Recognising multi-digit numbers in photographs captured at street level is an important component of modern-day map making. A classic example of a corpus of such street-level photographs is Google’s Street View imagery composed of hundreds of millions of geo-located 360-degree panoramic images.
Objective
Part A: To build a classifier that can use the given parameters to determine the signal strength or quality.

Part B: To build a digit classifier on the SVHN (Street View Housing Number) dataset.

PART A
PROJECT OBJECTIVE: To build a classifier which can use the given parameters to determine the signal strength or quality.

Data dictionary
The data set contains information on various signal tests performed:

Parameters: Various measurable signal parameters.

Signal_Quality: Final signal strength or quality

Libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
%matplotlib inline
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import roc_curve, auc
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras import optimizers, layers, models
from tensorflow.keras.losses import CategoricalCrossentropy
from keras.utils import to_categorical

import h5py
Import dataset
#  mount google collab

from google.colab import drive
drive.mount('/content/drive')
Mounted at /content/drive
Part A - Q1 A
Read the ‘Signals.csv’ as DatFrame and import required libraries.
Points 2

Read dataset

#  read csv file from google drive

df_sig = pd.read_csv('/content/drive/MyDrive/NN Project Data - Signal.csv') # Replace 'your_file.csv' with the actual file path in your Google Drive
Analyzing data set

# read first five rows of dataset
df_sig.head()
Parameter 1	Parameter 2	Parameter 3	Parameter 4	Parameter 5	Parameter 6	Parameter 7	Parameter 8	Parameter 9	Parameter 10	Parameter 11	Signal_Strength
0	7.4	0.70	0.00	1.9	0.076	11.0	34.0	0.9978	3.51	0.56	9.4	5
1	7.8	0.88	0.00	2.6	0.098	25.0	67.0	0.9968	3.20	0.68	9.8	5
2	7.8	0.76	0.04	2.3	0.092	15.0	54.0	0.9970	3.26	0.65	9.8	5
3	11.2	0.28	0.56	1.9	0.075	17.0	60.0	0.9980	3.16	0.58	9.8	6
4	7.4	0.70	0.00	1.9	0.076	11.0	34.0	0.9978	3.51	0.56	9.4	5
# Read last five rows of dataset
df_sig.tail()
Parameter 1	Parameter 2	Parameter 3	Parameter 4	Parameter 5	Parameter 6	Parameter 7	Parameter 8	Parameter 9	Parameter 10	Parameter 11	Signal_Strength
1594	6.2	0.600	0.08	2.0	0.090	32.0	44.0	0.99490	3.45	0.58	10.5	5
1595	5.9	0.550	0.10	2.2	0.062	39.0	51.0	0.99512	3.52	0.76	11.2	6
1596	6.3	0.510	0.13	2.3	0.076	29.0	40.0	0.99574	3.42	0.75	11.0	6
1597	5.9	0.645	0.12	2.0	0.075	32.0	44.0	0.99547	3.57	0.71	10.2	5
1598	6.0	0.310	0.47	3.6	0.067	18.0	42.0	0.99549	3.39	0.66	11.0	6
Part A - Q1 B
Check for missing values and print percentage for each attribute.
Points 2

# Check for missing values and  percentage for each attribute.
missing_values = df_sig.isnull().sum()
percentage_missing = (missing_values / len(df_sig)) * 100
print(f"Missing Values:\n{missing_values}")
print(f"\nPercentage of Missing Values:\n{percentage_missing}")
Missing Values:
Parameter 1        0
Parameter 2        0
Parameter 3        0
Parameter 4        0
Parameter 5        0
Parameter 6        0
Parameter 7        0
Parameter 8        0
Parameter 9        0
Parameter 10       0
Parameter 11       0
Signal_Strength    0
dtype: int64

Percentage of Missing Values:
Parameter 1        0.0
Parameter 2        0.0
Parameter 3        0.0
Parameter 4        0.0
Parameter 5        0.0
Parameter 6        0.0
Parameter 7        0.0
Parameter 8        0.0
Parameter 9        0.0
Parameter 10       0.0
Parameter 11       0.0
Signal_Strength    0.0
dtype: float64
The above dataset has no missing values
# information of the dataset
df_sig.info()
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 1599 entries, 0 to 1598
Data columns (total 12 columns):
 #   Column           Non-Null Count  Dtype  
---  ------           --------------  -----  
 0   Parameter 1      1599 non-null   float64
 1   Parameter 2      1599 non-null   float64
 2   Parameter 3      1599 non-null   float64
 3   Parameter 4      1599 non-null   float64
 4   Parameter 5      1599 non-null   float64
 5   Parameter 6      1599 non-null   float64
 6   Parameter 7      1599 non-null   float64
 7   Parameter 8      1599 non-null   float64
 8   Parameter 9      1599 non-null   float64
 9   Parameter 10     1599 non-null   float64
 10  Parameter 11     1599 non-null   float64
 11  Signal_Strength  1599 non-null   int64  
dtypes: float64(11), int64(1)
memory usage: 150.0 KB
The above dataset contain float64(11) and signal strength as int64 which are all non-null values.
Part A - Q1 C
Check for presence of duplicate records in the dataset and impute with appropriate method.
Points 2

#  Presence of duplicate records in the dataset
df_sig.duplicated().sum()
240
The dataset has 240 duplicate values present in it.
# Check for duplicate rows in the dataset
duplicate_rows = df_sig[df_sig.duplicated()]

# Display any duplicate rows found
print("Duplicate Rows:")
duplicate_rows
Duplicate Rows:
Parameter 1	Parameter 2	Parameter 3	Parameter 4	Parameter 5	Parameter 6	Parameter 7	Parameter 8	Parameter 9	Parameter 10	Parameter 11	Signal_Strength
4	7.4	0.700	0.00	1.90	0.076	11.0	34.0	0.99780	3.51	0.56	9.4	5
11	7.5	0.500	0.36	6.10	0.071	17.0	102.0	0.99780	3.35	0.80	10.5	5
27	7.9	0.430	0.21	1.60	0.106	10.0	37.0	0.99660	3.17	0.91	9.5	5
40	7.3	0.450	0.36	5.90	0.074	12.0	87.0	0.99780	3.33	0.83	10.5	5
65	7.2	0.725	0.05	4.65	0.086	4.0	11.0	0.99620	3.41	0.39	10.9	5
...	...	...	...	...	...	...	...	...	...	...	...	...
1563	7.2	0.695	0.13	2.00	0.076	12.0	20.0	0.99546	3.29	0.54	10.1	5
1564	7.2	0.695	0.13	2.00	0.076	12.0	20.0	0.99546	3.29	0.54	10.1	5
1567	7.2	0.695	0.13	2.00	0.076	12.0	20.0	0.99546	3.29	0.54	10.1	5
1581	6.2	0.560	0.09	1.70	0.053	24.0	32.0	0.99402	3.54	0.60	11.3	5
1596	6.3	0.510	0.13	2.30	0.076	29.0	40.0	0.99574	3.42	0.75	11.0	6
240 rows × 12 columns

# shape of the dataset
df_sig.shape
(1599, 12)
The dataset has rows - 1599 and columns - 12
# Removing the duplicate rows
df_sig = df_sig.drop_duplicates()
# shape of the dataset after removing the duplicates
df_sig.shape
(1359, 12)
Shape of the dataset after removing the duplicates rows - 1359 and columns - 12
# Statistical summary of dataset
df_sig.describe().T
count	mean	std	min	25%	50%	75%	max
Parameter 1	1359.0	8.310596	1.736990	4.60000	7.1000	7.9000	9.20000	15.90000
Parameter 2	1359.0	0.529478	0.183031	0.12000	0.3900	0.5200	0.64000	1.58000
Parameter 3	1359.0	0.272333	0.195537	0.00000	0.0900	0.2600	0.43000	1.00000
Parameter 4	1359.0	2.523400	1.352314	0.90000	1.9000	2.2000	2.60000	15.50000
Parameter 5	1359.0	0.088124	0.049377	0.01200	0.0700	0.0790	0.09100	0.61100
Parameter 6	1359.0	15.893304	10.447270	1.00000	7.0000	14.0000	21.00000	72.00000
Parameter 7	1359.0	46.825975	33.408946	6.00000	22.0000	38.0000	63.00000	289.00000
Parameter 8	1359.0	0.996709	0.001869	0.99007	0.9956	0.9967	0.99782	1.00369
Parameter 9	1359.0	3.309787	0.155036	2.74000	3.2100	3.3100	3.40000	4.01000
Parameter 10	1359.0	0.658705	0.170667	0.33000	0.5500	0.6200	0.73000	2.00000
Parameter 11	1359.0	10.432315	1.082065	8.40000	9.5000	10.2000	11.10000	14.90000
Signal_Strength	1359.0	5.623252	0.823578	3.00000	5.0000	6.0000	6.00000	8.00000
# Create a correlation matrix
corr_matrix = df_sig.corr()

# Plotting the heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix of Signal Dataset')
plt.show()
No description has been provided for this image
Parameter 11 has the strongest positive correlation (0.48) with Signal Strength.

Parameter 2 has the strongest negative correlation (-0.39) with Signal Strength.

Other parameters show weak or negligible correlation with Signal Strength.

Part A - Q1 D
Visualise distribution of the target variable.

Points 2

# nunique in dataset in target variable signal strength
df_sig['Signal_Strength'].nunique()
6
# Distribition of target variable singnal strength
sns.set(style="whitegrid")
plt.figure(figsize=(6, 5))
sns.countplot(x='Signal_Strength', data=df_sig, palette='muted')
plt.title('Distribution of Signal Strength')
plt.xlabel('Signal Strength')
plt.ylabel('Count')
plt.show()
No description has been provided for this image
The majority of the data points are concentrated around Signal Strength values of 5 and 6, with their counts being the highest (~700 for 5 and slightly lower for 6).

Signal Strength values of 3, 4, and 8 have significantly lower counts, indicating they occur infrequently

Part A - Q1 E
Share insights from the initial data analysis (at least 2).
Points 2
INSIGHTS

Parameters 4, 6, and 7 show potential outliers based on their max values

Parameters like 11 and Signal Strength have a relatively tight spread.

Signal Strength:

Mean: 5.64, Std: 0.81.
Range: 3 to 8, with most values concentrated at 5 or 6, consistent with the plot above.
There can be Skewness toward higher values .

Parameters with Potential Outliers:

Parameter 4: Max value (15.5) is far from the 75th percentile (2.6).
Parameter 6: Wide range (1 to 72) with a high standard deviation (10.46).
Parameter 7: Very large max value (289), indicating skewed distribution.
Consistent Parameters:

Parameter 8: Minimal variability (Std = 0.0019) and a very narrow range (0.99007 to 1.00369).
Parameter 9: Small spread (Std = 0.154) with values concentrated around the mean (3.31)
The majority of the data points are concentrated around Signal Strength values of 5 and 6, with their counts being the highest (~700 for 5 and slightly lower for 6).

Signal Strength values of 3, 4, and 8 have significantly lower counts, indicating they occur infrequently

Part A - Q2 A
Split the data into X & Y.

Points 1

Split data

# split data into x-input features and y-target
x= df_sig.drop('Signal_Strength', axis=1)
y= df_sig['Signal_Strength']
# shape of input features and target
print("Shape of x:",x.shape)
print("Shape of y:",y.shape)
Shape of x: (1359, 11)
Shape of y: (1359,)
Part A - Q2 B
Split the data into train & test with 70:30 proportion.

Points 1

# Split data into train and test with 70:30 proportion
x_train,x_test,y_train,y_test= train_test_split(x, y, test_size=0.3, random_state=1)
Part A - Q2 C
Print shape of all the 4 variables and verify if train and test data is in sync.

Points 1

print("Shape of x_train:", x_train.shape)
print("Shape of x_test:", x_test.shape)
print("Shape of y_train:", y_train.shape)
print("Shape of y_test:", y_test.shape)
Shape of x_train: (951, 11)
Shape of x_test: (408, 11)
Shape of y_train: (951,)
Shape of y_test: (408,)
# verify if train and test dataset are in sync
train_test_sync = (x_train.index == y_train.index).all() and (x_test.index == y_test.index).all()
if train_test_sync:
    print("Train and test data are in sync.")
else:
    print("Train and test data are not in sync. Check the data split.")
Train and test data are in sync.
Shape of x_train: (951, 11)
Shape of x_test: (408, 11)
Shape of y_train: (951,)
Shape of y_test: (408,)
Train and test data are in sync.
Part A - Q2 D -
Normalise the train and test data with appropriate method.

Points 2

# intialize the standardscaler
scaler = StandardScaler()
# Fit the scaler on test data and train data
x_train_scaled= scaler.fit_transform(x_train)
x_test_scaled= scaler.transform(x_test)
Part A - Q2 E -
Transform Labels into format acceptable by Neural Network

Points 2

#  import libraries for labelbinarizer

from sklearn.preprocessing import LabelBinarizer
# Initialize the LabelBinarizer
label_binarizer = LabelBinarizer()
transform the categorical labels (Y_train and Y_test) into a one-hot encoded format using LabelBinarizer. The resulting DataFrames Y_train_encoded and Y_test_encoded will have binary columns representing each class.
y_train_encoded = label_binarizer.fit_transform(y_train)
y_test_encoded = label_binarizer.transform(y_test)
Part A - Q3 A -
Design a Neural Network to train a classifier.

Points 3

# Initialize the neural network model
model = Sequential()

# Add layers to the model
model.add(Dense(64, activation='relu', input_shape=(11,)))  # Input layer with 11 input features
model.add(Dense(32, activation='relu'))  # Hidden layer
model.add(Dense(16, activation='relu'))  # Hidden layer
model.add(Dense(6, activation='softmax'))  # Output layer with six neurons for six classes

# Compile the model
model.compile(optimizer='adam', loss='CategoricalCrossentropy', metrics=['accuracy'])
model.summary()
Model: "sequential"
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┓
┃ Layer (type)                         ┃ Output Shape                ┃         Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━┩
│ dense (Dense)                        │ (None, 64)                  │             768 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ dense_1 (Dense)                      │ (None, 32)                  │           2,080 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ dense_2 (Dense)                      │ (None, 16)                  │             528 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ dense_3 (Dense)                      │ (None, 6)                   │             102 │
└──────────────────────────────────────┴─────────────────────────────┴─────────────────┘
 Total params: 3,478 (13.59 KB)
 Trainable params: 3,478 (13.59 KB)
 Non-trainable params: 0 (0.00 B)
Total params: 3,478 (13.59 KB)
Trainable params: 3,478 (13.59 KB)
Non-trainable params: 0 (0.00 B)
Part A - Q3 B
Train the classifier using previously designed Architecture

Points 2

# train the classifier
history = model.fit(x_train_scaled, y_train_encoded, epochs=50, batch_size=32, validation_data=(x_test_scaled, y_test_encoded))
Epoch 1/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 2s 13ms/step - accuracy: 0.3660 - loss: 1.6971 - val_accuracy: 0.5270 - val_loss: 1.4233
Epoch 2/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.5970 - loss: 1.2772 - val_accuracy: 0.5270 - val_loss: 1.1943
Epoch 3/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.5955 - loss: 1.0569 - val_accuracy: 0.5221 - val_loss: 1.1378
Epoch 4/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.6033 - loss: 0.9734 - val_accuracy: 0.5270 - val_loss: 1.1073
Epoch 5/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.5984 - loss: 0.9729 - val_accuracy: 0.5417 - val_loss: 1.1041
Epoch 6/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.6301 - loss: 0.8778 - val_accuracy: 0.5245 - val_loss: 1.1072
Epoch 7/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.6207 - loss: 0.8975 - val_accuracy: 0.5417 - val_loss: 1.1089
Epoch 8/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.6308 - loss: 0.9207 - val_accuracy: 0.5319 - val_loss: 1.1347
Epoch 9/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.6266 - loss: 0.8611 - val_accuracy: 0.5417 - val_loss: 1.1196
Epoch 10/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.6110 - loss: 0.9009 - val_accuracy: 0.5368 - val_loss: 1.1227
Epoch 11/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.6416 - loss: 0.8659 - val_accuracy: 0.5368 - val_loss: 1.1200
Epoch 12/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.6424 - loss: 0.8514 - val_accuracy: 0.5515 - val_loss: 1.1208
Epoch 13/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 7ms/step - accuracy: 0.6592 - loss: 0.8500 - val_accuracy: 0.5564 - val_loss: 1.1229
Epoch 14/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.6370 - loss: 0.8211 - val_accuracy: 0.5539 - val_loss: 1.1263
Epoch 15/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.6506 - loss: 0.8103 - val_accuracy: 0.5564 - val_loss: 1.1348
Epoch 16/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.6522 - loss: 0.8159 - val_accuracy: 0.5466 - val_loss: 1.1509
Epoch 17/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.6566 - loss: 0.7991 - val_accuracy: 0.5515 - val_loss: 1.1459
Epoch 18/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.6549 - loss: 0.8175 - val_accuracy: 0.5564 - val_loss: 1.1428
Epoch 19/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.6560 - loss: 0.8067 - val_accuracy: 0.5441 - val_loss: 1.1571
Epoch 20/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 7ms/step - accuracy: 0.6479 - loss: 0.8214 - val_accuracy: 0.5613 - val_loss: 1.1562
Epoch 21/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.6378 - loss: 0.8155 - val_accuracy: 0.5686 - val_loss: 1.1502
Epoch 22/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.6644 - loss: 0.8003 - val_accuracy: 0.5686 - val_loss: 1.1556
Epoch 23/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 7ms/step - accuracy: 0.7021 - loss: 0.7551 - val_accuracy: 0.5662 - val_loss: 1.1554
Epoch 24/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 10ms/step - accuracy: 0.6647 - loss: 0.7597 - val_accuracy: 0.5833 - val_loss: 1.1587
Epoch 25/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 1s 7ms/step - accuracy: 0.6886 - loss: 0.7513 - val_accuracy: 0.5613 - val_loss: 1.1683
Epoch 26/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.6775 - loss: 0.7698 - val_accuracy: 0.5564 - val_loss: 1.1843
Epoch 27/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 9ms/step - accuracy: 0.6893 - loss: 0.7399 - val_accuracy: 0.5539 - val_loss: 1.1908
Epoch 28/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.7141 - loss: 0.7409 - val_accuracy: 0.5809 - val_loss: 1.1695
Epoch 29/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 7ms/step - accuracy: 0.7033 - loss: 0.7271 - val_accuracy: 0.5686 - val_loss: 1.1763
Epoch 30/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 7ms/step - accuracy: 0.6991 - loss: 0.7355 - val_accuracy: 0.5735 - val_loss: 1.1867
Epoch 31/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 8ms/step - accuracy: 0.7025 - loss: 0.7526 - val_accuracy: 0.5833 - val_loss: 1.1868
Epoch 32/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 8ms/step - accuracy: 0.7054 - loss: 0.7355 - val_accuracy: 0.5515 - val_loss: 1.2110
Epoch 33/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 7ms/step - accuracy: 0.6986 - loss: 0.7264 - val_accuracy: 0.5735 - val_loss: 1.1915
Epoch 34/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 8ms/step - accuracy: 0.7223 - loss: 0.6883 - val_accuracy: 0.5686 - val_loss: 1.2112
Epoch 35/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 8ms/step - accuracy: 0.7233 - loss: 0.7132 - val_accuracy: 0.5613 - val_loss: 1.2077
Epoch 36/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 8ms/step - accuracy: 0.7226 - loss: 0.6981 - val_accuracy: 0.5637 - val_loss: 1.2115
Epoch 37/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.7035 - loss: 0.7226 - val_accuracy: 0.5784 - val_loss: 1.2326
Epoch 38/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.7292 - loss: 0.6589 - val_accuracy: 0.5490 - val_loss: 1.2235
Epoch 39/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.7236 - loss: 0.6793 - val_accuracy: 0.5588 - val_loss: 1.2345
Epoch 40/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.7223 - loss: 0.6668 - val_accuracy: 0.5515 - val_loss: 1.2383
Epoch 41/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.7262 - loss: 0.6582 - val_accuracy: 0.5490 - val_loss: 1.2460
Epoch 42/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.7291 - loss: 0.6637 - val_accuracy: 0.5588 - val_loss: 1.2591
Epoch 43/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.7593 - loss: 0.6328 - val_accuracy: 0.5515 - val_loss: 1.2493
Epoch 44/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.7139 - loss: 0.6520 - val_accuracy: 0.5515 - val_loss: 1.2738
Epoch 45/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.7636 - loss: 0.6085 - val_accuracy: 0.5490 - val_loss: 1.2654
Epoch 46/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.7661 - loss: 0.6003 - val_accuracy: 0.5466 - val_loss: 1.2741
Epoch 47/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.7463 - loss: 0.6227 - val_accuracy: 0.5662 - val_loss: 1.2864
Epoch 48/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.7307 - loss: 0.6466 - val_accuracy: 0.5441 - val_loss: 1.2816
Epoch 49/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.7337 - loss: 0.6276 - val_accuracy: 0.5515 - val_loss: 1.2896
Epoch 50/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 0.7561 - loss: 0.5992 - val_accuracy: 0.5392 - val_loss: 1.3004
Part A - Q3 C
Plot 2 separate visuals.

i. Training Loss and Validation Loss
ii. Training Accuracy and Validation Accuracy
Points 3

# Plot training and validation loss
plt.figure(figsize=(10, 5))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Training and Validation Loss')
plt.show()
No description has been provided for this image
# Plot training and validation accuracy
plt.figure(figsize=(10, 5))
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Training and Validation Accuracy')
plt.show()
No description has been provided for this image
Part A - Q3 D
Design new architecture/update existing architecture in attempt to improve the performance of the model.
Points 2

# Define a new model with dropout layers
model = Sequential()
model.add(Dense(64, activation='relu', input_shape=(11,)))
model.add(Dropout(0.5))  # Adding dropout layer with 30% dropout rate
model.add(Dense(32, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(6, activation='softmax'))

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
# train the classifier with the updated architecture
history = model.fit(x_train_scaled, y_train_encoded, epochs=50, batch_size=32, validation_data=(x_test_scaled, y_test_encoded))
Epoch 1/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 2s 14ms/step - accuracy: 0.2934 - loss: 1.8381 - val_accuracy: 0.4902 - val_loss: 1.4951
Epoch 2/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.3941 - loss: 1.5559 - val_accuracy: 0.5123 - val_loss: 1.3340
Epoch 3/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.4407 - loss: 1.4285 - val_accuracy: 0.5098 - val_loss: 1.2527
Epoch 4/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.4714 - loss: 1.3116 - val_accuracy: 0.5294 - val_loss: 1.1962
Epoch 5/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 8ms/step - accuracy: 0.4910 - loss: 1.2642 - val_accuracy: 0.5294 - val_loss: 1.1631
Epoch 6/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 7ms/step - accuracy: 0.5317 - loss: 1.2363 - val_accuracy: 0.5319 - val_loss: 1.1434
Epoch 7/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 8ms/step - accuracy: 0.5236 - loss: 1.2038 - val_accuracy: 0.5270 - val_loss: 1.1266
Epoch 8/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 7ms/step - accuracy: 0.5541 - loss: 1.1689 - val_accuracy: 0.5294 - val_loss: 1.1208
Epoch 9/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.4945 - loss: 1.1692 - val_accuracy: 0.5172 - val_loss: 1.1104
Epoch 10/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.5448 - loss: 1.1175 - val_accuracy: 0.5196 - val_loss: 1.1021
Epoch 11/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.5244 - loss: 1.1467 - val_accuracy: 0.5147 - val_loss: 1.0968
Epoch 12/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 0.5613 - loss: 1.1453 - val_accuracy: 0.5172 - val_loss: 1.0908
Epoch 13/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.5557 - loss: 1.1009 - val_accuracy: 0.5221 - val_loss: 1.0906
Epoch 14/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.5640 - loss: 1.0550 - val_accuracy: 0.5147 - val_loss: 1.0843
Epoch 15/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.5502 - loss: 1.0599 - val_accuracy: 0.5147 - val_loss: 1.0831
Epoch 16/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.5579 - loss: 1.0764 - val_accuracy: 0.5147 - val_loss: 1.0835
Epoch 17/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 8ms/step - accuracy: 0.5709 - loss: 1.0351 - val_accuracy: 0.5147 - val_loss: 1.0830
Epoch 18/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 7ms/step - accuracy: 0.5525 - loss: 1.0587 - val_accuracy: 0.5147 - val_loss: 1.0802
Epoch 19/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 7ms/step - accuracy: 0.5802 - loss: 1.0150 - val_accuracy: 0.5147 - val_loss: 1.0787
Epoch 20/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 1s 34ms/step - accuracy: 0.5562 - loss: 1.0620 - val_accuracy: 0.5172 - val_loss: 1.0797
Epoch 21/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 1s 33ms/step - accuracy: 0.5788 - loss: 0.9860 - val_accuracy: 0.5270 - val_loss: 1.0798
Epoch 22/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 1s 36ms/step - accuracy: 0.5662 - loss: 1.0356 - val_accuracy: 0.5221 - val_loss: 1.0756
Epoch 23/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.5863 - loss: 1.0699 - val_accuracy: 0.5196 - val_loss: 1.0778
Epoch 24/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.5832 - loss: 0.9577 - val_accuracy: 0.5221 - val_loss: 1.0802
Epoch 25/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 0.5776 - loss: 1.0066 - val_accuracy: 0.5172 - val_loss: 1.0787
Epoch 26/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.5731 - loss: 1.0445 - val_accuracy: 0.5245 - val_loss: 1.0774
Epoch 27/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.5899 - loss: 0.9545 - val_accuracy: 0.5319 - val_loss: 1.0855
Epoch 28/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.5856 - loss: 0.9709 - val_accuracy: 0.5196 - val_loss: 1.0856
Epoch 29/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.5942 - loss: 0.9851 - val_accuracy: 0.5245 - val_loss: 1.0796
Epoch 30/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.6035 - loss: 1.0357 - val_accuracy: 0.5270 - val_loss: 1.0799
Epoch 31/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.5530 - loss: 1.0328 - val_accuracy: 0.5294 - val_loss: 1.0783
Epoch 32/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.6073 - loss: 0.9736 - val_accuracy: 0.5319 - val_loss: 1.0774
Epoch 33/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 0.6109 - loss: 0.9975 - val_accuracy: 0.5270 - val_loss: 1.0808
Epoch 34/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.5728 - loss: 1.0134 - val_accuracy: 0.5294 - val_loss: 1.0790
Epoch 35/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.6044 - loss: 0.9845 - val_accuracy: 0.5294 - val_loss: 1.0814
Epoch 36/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.5922 - loss: 0.9600 - val_accuracy: 0.5245 - val_loss: 1.0809
Epoch 37/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.5870 - loss: 0.9440 - val_accuracy: 0.5343 - val_loss: 1.0802
Epoch 38/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.5664 - loss: 0.9812 - val_accuracy: 0.5466 - val_loss: 1.0792
Epoch 39/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.5729 - loss: 0.9845 - val_accuracy: 0.5319 - val_loss: 1.0795
Epoch 40/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.6363 - loss: 0.9812 - val_accuracy: 0.5270 - val_loss: 1.0818
Epoch 41/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.5908 - loss: 0.9233 - val_accuracy: 0.5392 - val_loss: 1.0849
Epoch 42/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.5803 - loss: 0.9621 - val_accuracy: 0.5490 - val_loss: 1.0830
Epoch 43/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.6126 - loss: 0.9606 - val_accuracy: 0.5515 - val_loss: 1.0856
Epoch 44/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.6275 - loss: 0.9181 - val_accuracy: 0.5490 - val_loss: 1.0800
Epoch 45/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.6097 - loss: 0.9380 - val_accuracy: 0.5417 - val_loss: 1.0810
Epoch 46/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.5841 - loss: 1.0076 - val_accuracy: 0.5417 - val_loss: 1.0825
Epoch 47/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.6127 - loss: 0.9648 - val_accuracy: 0.5441 - val_loss: 1.0823
Epoch 48/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.5927 - loss: 0.9430 - val_accuracy: 0.5490 - val_loss: 1.0826
Epoch 49/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.6052 - loss: 0.9165 - val_accuracy: 0.5466 - val_loss: 1.0854
Epoch 50/50
30/30 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.6139 - loss: 0.9340 - val_accuracy: 0.5441 - val_loss: 1.0893
Part A - Q3 E
Plot visuals as in Q3.C and share insights about difference observed in both the models.
Points 3

# plotting  training and validation loss
plt.figure(figsize=(10, 5))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Training and Validation Loss')
plt.show()
No description has been provided for this image
# plot training and validation accuracy
plt.figure(figsize=(10, 5))
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Training and Validation Accuracy')
plt.show()
No description has been provided for this image
INSIGHTS
TRAINING VS VALIDATION LOSS

ORIGINAL MODEL
Started
training loss of - 1.65
validation loss of - 1.45
Final
training loss of - 0.62
validation loss of - 1.3
The gap between training and validation loss varied over epochs

UPDATED MODEL
Started
traing loss - 1.75
validation loss - 1.45
Final
training loss - 0.95
validation loss - 1.1
There is decrease in gap between training and validation loss compared to original model

The training loss decreases steadily, reaching around 0.62, which indicates that the model is fitting the training data well.

The validation loss stops decreasing early and starts to increase after around epoch 10, suggesting the model is overfitting.

By the end, there is a large gap between training and validation loss, meaning the model is memorizing training data but failing to generalize to unseen data.

TRAINING VS VALIDATION ACCURACY

ORIGINAL MODEL
Started
training accuracy of - 0.32
validation accuracy of - 0.48
Final
training accuracy of - 0.73
validation accuracy of - 0.55 increased over epochs
There is a gap between training and validation accuracy throughtout the epochs

UPDATED MODEL
Started
traing accuracy - 0.30
validation accuracy - 0.47
Final
training accuracy - 0.60
validation accuracy - 0.55
Decreased gap between training and validation accuracy compared to the original model

The original model has higher training accuracy (~0.73) but shows signs of overfitting as the validation accuracy stagnates.

The updated model has better generalization since training and validation accuracy are closer (~0.60 vs. ~0.55).

Both models showed signs of overfitting, but the updated model demonstrated improvements in reducing overfitting tendencies.
PART B
The SVHN is a real-world image dataset for developing machine learning and object recognition algorithms with the minimal requirement on data formatting but comes from a significantly harder, unsolved, real-world problem (recognizing digits and numbers in natural scene images). SVHN is obtained from house numbers in Google Street View images

PROJECT OBJECTIVE
To build a digit classifier on the SVHN (Street View Housing Number) dataset.

PART B - Q1,Q2, Q3
1A - Read the .h5 file and assign to a variable.(POINTS -2)

1B - Print all the keys from the .h5 file.(POINTS - 1)

1C - Split the data into X_train, X_test, Y_train, Y_test(POINTS -2)

# read .h5 file from google drive and assign to variable

import h5py
from google.colab import drive

drive.mount('/content/drive')

# Replace 'path/to/your/file.h5' with the actual path to your .h5 file in Google Drive
file_path = '/content/drive/MyDrive/Autonomous_Vehicles_SVHN_single_grey1.h5'
Drive already mounted at /content/drive; to attempt to forcibly remount, call drive.mount("/content/drive", force_remount=True).
# Read the .h5 file and assign it to a variable
with h5py.File(file_path, 'r') as f:
    # Access and print the datasets within the .h5 file
     print("Groups in the file:", list(f.keys()))
     # Access the datasets
     X_train = f['X_train'][:]
     X_test = f['X_test'][:]
     X_val = f['X_val'][:]
     y_train = f['y_train'][:]
     y_test = f['y_test'][:]
     y_val = f['y_val'][:]
Groups in the file: ['X_test', 'X_train', 'X_val', 'y_test', 'y_train', 'y_val']
The data is already splitted into X_train, X_test, Y_train, Y_test

PART B - 2A
(POINTS -1)

Print shape of all the 4 data split into x, y, train, test to verify if x & y is in sync.

print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)
print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)
X_train shape: (42000, 32, 32)
y_train shape: (42000,)
X_test shape: (18000, 32, 32)
y_test shape: (18000,)
X and Y datasets are in sync

PART B -2B
Visualize first 10 images in train data and print its corresponding labels.

(POINTS -4)

plt.figure(figsize=(9, 1))
for i in range(10):
    plt.subplot(1, 10, i + 1)
    plt.imshow(X_train[i], cmap='gray')
    plt.axis('off')
plt.show()

# Print the corresponding labels
print("Labels for the first 10 images in the training set:")
print(y_train[:10])
No description has been provided for this image
Labels for the first 10 images in the training set:
[2 6 7 4 4 0 3 0 7 3]
PART B - 2C
Reshape all the images with appropriate shape update the data in same variable.

(POINTS -3)

# Reshape the images in the dataset
X_train = np.reshape(X_train, (X_train.shape[0], 32, 32, 1))
X_test = np.reshape(X_test, (X_test.shape[0], 32, 32, 1))

print("Updated shapes after reshaping:")
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
Updated shapes after reshaping:
X_train shape: (42000, 32, 32, 1)
X_test shape: (18000, 32, 32, 1)
PART B - 2D
Normalise the images i.e. Normalise the pixel values.

(POINTS -2)

# Normalize pixel values
X_train = X_train / 255.0
X_test = X_test / 255.0
PART B - 2E
Transform Labels into format acceptable by Neural Network

(POINTS -2)

# Transform labels to categorical
num_classes = 10  # (digits 0 to 9)
y_train = to_categorical(y_train, num_classes)
y_test = to_categorical(y_test, num_classes)
PART B - 2F
Print total Number of classes in the Dataset.

(POINTS -1)

num_class = len(np.unique(y_train))
print("Total number of classes in the dataset:", num_class)
Total number of classes in the dataset: 2

Model Training & Evaluation using Neural Network

PART B - 3A
Design a Neural Network to train a classifier.

(POINTS -3)

# Define the neural network model
model = models.Sequential()

# Flatten the input data
model.add(layers.Flatten(input_shape=(32, 32)))
model.add(layers.Dense(128, activation='relu'))
model.add(layers.Dense(64, activation='relu'))
model.add(layers.Dense(num_classes, activation='softmax'))

# Compile the model
model.compile(optimizer='adam',
              loss='CategoricalCrossentropy',
              metrics=['accuracy'])
model.summary()
Model: "sequential_2"
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┓
┃ Layer (type)                         ┃ Output Shape                ┃         Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━┩
│ flatten (Flatten)                    │ (None, 1024)                │               0 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ dense_7 (Dense)                      │ (None, 128)                 │         131,200 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ dense_8 (Dense)                      │ (None, 64)                  │           8,256 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ dense_9 (Dense)                      │ (None, 10)                  │             650 │
└──────────────────────────────────────┴─────────────────────────────┴─────────────────┘
 Total params: 140,106 (547.29 KB)
 Trainable params: 140,106 (547.29 KB)
 Non-trainable params: 0 (0.00 B)
PART B - 3B
Train the classifier using previously designed Architecture

(POINTS -3)

history = model.fit(X_train, y_train,
                    epochs=50,
                    batch_size=64,
                    validation_data=(X_test, y_test))
Epoch 1/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 7s 8ms/step - accuracy: 0.1019 - loss: 2.3131 - val_accuracy: 0.2057 - val_loss: 2.1448
Epoch 2/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 4s 6ms/step - accuracy: 0.2854 - loss: 1.9528 - val_accuracy: 0.4678 - val_loss: 1.5907
Epoch 3/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 4s 5ms/step - accuracy: 0.4796 - loss: 1.5377 - val_accuracy: 0.5307 - val_loss: 1.3929
Epoch 4/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 7s 7ms/step - accuracy: 0.5390 - loss: 1.3827 - val_accuracy: 0.5587 - val_loss: 1.3208
Epoch 5/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 3s 5ms/step - accuracy: 0.5611 - loss: 1.3214 - val_accuracy: 0.5474 - val_loss: 1.3349
Epoch 6/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 3s 5ms/step - accuracy: 0.5721 - loss: 1.2979 - val_accuracy: 0.5854 - val_loss: 1.2578
Epoch 7/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 3s 5ms/step - accuracy: 0.5791 - loss: 1.2777 - val_accuracy: 0.5967 - val_loss: 1.2384
Epoch 8/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 6s 8ms/step - accuracy: 0.5869 - loss: 1.2612 - val_accuracy: 0.5842 - val_loss: 1.2696
Epoch 9/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 3s 5ms/step - accuracy: 0.5936 - loss: 1.2475 - val_accuracy: 0.5713 - val_loss: 1.2991
Epoch 10/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 5s 5ms/step - accuracy: 0.5956 - loss: 1.2446 - val_accuracy: 0.6014 - val_loss: 1.2264
Epoch 11/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 5s 7ms/step - accuracy: 0.5996 - loss: 1.2268 - val_accuracy: 0.6071 - val_loss: 1.2174
Epoch 12/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 4s 6ms/step - accuracy: 0.5999 - loss: 1.2247 - val_accuracy: 0.6041 - val_loss: 1.2236
Epoch 13/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 3s 5ms/step - accuracy: 0.6038 - loss: 1.2176 - val_accuracy: 0.6109 - val_loss: 1.2106
Epoch 14/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 7s 7ms/step - accuracy: 0.6034 - loss: 1.2211 - val_accuracy: 0.5995 - val_loss: 1.2443
Epoch 15/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 4s 6ms/step - accuracy: 0.6101 - loss: 1.2112 - val_accuracy: 0.6201 - val_loss: 1.1884
Epoch 16/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 4s 5ms/step - accuracy: 0.6093 - loss: 1.2090 - val_accuracy: 0.6222 - val_loss: 1.1819
Epoch 17/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 4s 6ms/step - accuracy: 0.6122 - loss: 1.1992 - val_accuracy: 0.6042 - val_loss: 1.2105
Epoch 18/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 5s 6ms/step - accuracy: 0.6146 - loss: 1.2009 - val_accuracy: 0.6183 - val_loss: 1.1898
Epoch 19/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 4s 5ms/step - accuracy: 0.6045 - loss: 1.2153 - val_accuracy: 0.6202 - val_loss: 1.1852
Epoch 20/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 7s 8ms/step - accuracy: 0.6146 - loss: 1.1872 - val_accuracy: 0.6204 - val_loss: 1.1905
Epoch 21/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 8s 5ms/step - accuracy: 0.6124 - loss: 1.2007 - val_accuracy: 0.6086 - val_loss: 1.2208
Epoch 22/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 8s 9ms/step - accuracy: 0.6156 - loss: 1.1984 - val_accuracy: 0.6252 - val_loss: 1.1738
Epoch 23/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 8s 5ms/step - accuracy: 0.6132 - loss: 1.1879 - val_accuracy: 0.6215 - val_loss: 1.1779
Epoch 24/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 5s 7ms/step - accuracy: 0.6212 - loss: 1.1783 - val_accuracy: 0.6273 - val_loss: 1.1723
Epoch 25/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 4s 6ms/step - accuracy: 0.6182 - loss: 1.1853 - val_accuracy: 0.6233 - val_loss: 1.1724
Epoch 26/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 3s 5ms/step - accuracy: 0.6219 - loss: 1.1747 - val_accuracy: 0.6124 - val_loss: 1.1881
Epoch 27/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 6s 7ms/step - accuracy: 0.6216 - loss: 1.1803 - val_accuracy: 0.6191 - val_loss: 1.1934
Epoch 28/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 5s 6ms/step - accuracy: 0.6220 - loss: 1.1790 - val_accuracy: 0.6243 - val_loss: 1.1704
Epoch 29/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 4s 5ms/step - accuracy: 0.6283 - loss: 1.1619 - val_accuracy: 0.6280 - val_loss: 1.1578
Epoch 30/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 7s 8ms/step - accuracy: 0.6240 - loss: 1.1682 - val_accuracy: 0.6271 - val_loss: 1.1563
Epoch 31/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 9s 5ms/step - accuracy: 0.6256 - loss: 1.1683 - val_accuracy: 0.6229 - val_loss: 1.1786
Epoch 32/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 5s 7ms/step - accuracy: 0.6269 - loss: 1.1622 - val_accuracy: 0.6226 - val_loss: 1.1725
Epoch 33/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 4s 6ms/step - accuracy: 0.6202 - loss: 1.1728 - val_accuracy: 0.6146 - val_loss: 1.1895
Epoch 34/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 4s 5ms/step - accuracy: 0.6256 - loss: 1.1617 - val_accuracy: 0.6102 - val_loss: 1.2020
Epoch 35/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 6s 7ms/step - accuracy: 0.6255 - loss: 1.1697 - val_accuracy: 0.6322 - val_loss: 1.1506
Epoch 36/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 4s 7ms/step - accuracy: 0.6294 - loss: 1.1555 - val_accuracy: 0.6156 - val_loss: 1.1889
Epoch 37/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 3s 5ms/step - accuracy: 0.6343 - loss: 1.1491 - val_accuracy: 0.6285 - val_loss: 1.1620
Epoch 38/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 5s 6ms/step - accuracy: 0.6277 - loss: 1.1574 - val_accuracy: 0.6230 - val_loss: 1.1735
Epoch 39/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 5s 8ms/step - accuracy: 0.6275 - loss: 1.1521 - val_accuracy: 0.6182 - val_loss: 1.1887
Epoch 40/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 3s 5ms/step - accuracy: 0.6315 - loss: 1.1449 - val_accuracy: 0.6221 - val_loss: 1.1821
Epoch 41/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 5s 5ms/step - accuracy: 0.6258 - loss: 1.1577 - val_accuracy: 0.6121 - val_loss: 1.1922
Epoch 42/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 6s 9ms/step - accuracy: 0.6344 - loss: 1.1429 - val_accuracy: 0.6306 - val_loss: 1.1530
Epoch 43/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 8s 5ms/step - accuracy: 0.6287 - loss: 1.1511 - val_accuracy: 0.6381 - val_loss: 1.1357
Epoch 44/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 5s 8ms/step - accuracy: 0.6341 - loss: 1.1405 - val_accuracy: 0.6347 - val_loss: 1.1444
Epoch 45/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 4s 6ms/step - accuracy: 0.6341 - loss: 1.1345 - val_accuracy: 0.6311 - val_loss: 1.1496
Epoch 46/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 4s 5ms/step - accuracy: 0.6298 - loss: 1.1426 - val_accuracy: 0.6343 - val_loss: 1.1439
Epoch 47/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 6s 7ms/step - accuracy: 0.6333 - loss: 1.1428 - val_accuracy: 0.6372 - val_loss: 1.1466
Epoch 48/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 4s 6ms/step - accuracy: 0.6354 - loss: 1.1275 - val_accuracy: 0.6395 - val_loss: 1.1290
Epoch 49/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 4s 5ms/step - accuracy: 0.6371 - loss: 1.1286 - val_accuracy: 0.6346 - val_loss: 1.1481
Epoch 50/50
657/657 ━━━━━━━━━━━━━━━━━━━━ 7s 8ms/step - accuracy: 0.6404 - loss: 1.1214 - val_accuracy: 0.6319 - val_loss: 1.1453
PART B - 3C
Evaluate performance of the model with appropriate metrics

(POINTS -2)

y_pred=model.predict(X_test)
563/563 ━━━━━━━━━━━━━━━━━━━━ 1s 2ms/step
# Convert one-hot encoded y_test to integer labels
y_test_int = np.argmax(y_test, axis=1)
# Convert predictions to class labels
y_pred_classes = np.argmax(y_pred, axis=1)
#check the performance of the model.

print(classification_report(y_test_int, y_pred_classes))
              precision    recall  f1-score   support

           0       0.57      0.69      0.63      1814
           1       0.58      0.71      0.64      1828
           2       0.62      0.63      0.63      1803
           3       0.63      0.60      0.61      1719
           4       0.72      0.73      0.72      1812
           5       0.58      0.64      0.61      1768
           6       0.66      0.67      0.66      1832
           7       0.66      0.68      0.67      1808
           8       0.67      0.48      0.56      1812
           9       0.67      0.48      0.56      1804

    accuracy                           0.63     18000
   macro avg       0.64      0.63      0.63     18000
weighted avg       0.64      0.63      0.63     18000

cm=confusion_matrix(y_test_int,y_pred_classes)

plt.figure(figsize=(9,7))
sns.heatmap(cm,annot=True,fmt='d')
plt.xlabel('Predicted')
plt.ylabel('Actuals')
plt.show()
No description has been provided for this image

PART B - 3D
Plot the training loss, validation loss vs number of epochs and training accuracy, validation accuracy vs number of epochs plot and write your observations on the same.

(POINTS -4)

plt.figure(figsize=(11, 5))

# Plotting training and validation loss
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training v/s Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
No description has been provided for this image
# Plotting training and validation accuracy
plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Training v/s Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
No description has been provided for this image
Both training and validation loss initially decreased significantly in the early epochs, indicating the model was learning and generalizing well.

There's a consistent decreasing trend in both training and validation loss up to around epoch 20

The training accuracy consistently increased with each epoch

Validation accuracy also increased but appeared to stagnate after around epoch 20, the model's performance plateaued and might not improve significantly beyond this point.

There is a clear indication of overfitting as the training accuracy continued to improve while the validation accuracy showed little improvement after a certain epoch.

The training loss continued to decrease, but the validation loss either stagnated or showed fluctuations, indicating a lack of generalization on unseen data.

