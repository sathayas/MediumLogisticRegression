import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report


# loading the data, creating binary target
bunch = load_breast_cancer(as_frame=True)
BrCaData = bunch.frame
BrCaData['Malignant'] = 1 - BrCaData.target    # Binary variable of malignancy
                                               # 0: benign
                                               # 1: malignant

# means according to malignancy
print(BrCaData.groupby('Malignant')['worst radius'].mean())

# data for logistic regression
BrCaFeatures = np.array(BrCaData['worst radius'])
BrCaTargets = np.array(BrCaData.Malignant)
featureNames = ['worst radius']
targetNames = ['Benign','Malignant']


# spliting the data into training and testing data sets
X_train, X_test, y_train, y_test = train_test_split(BrCaFeatures, BrCaTargets,
                                                    test_size=0.33, random_state=0, stratify=BrCaTargets)
X_train = X_train.reshape(-1,1)
X_test = X_test.reshape(-1,1)

# Fitting the logistic regression to the training data
BrCaLR = LogisticRegression()
BrCaLR.fit(X_train,y_train)


# Printing out the odds ratios
print('Feature    \tOdds Ratio')
for i,iFeature in enumerate(featureNames):
    print('%-12s' % iFeature, end='')
    # Odds ratio associated with each feature (unit increase)
    print('\t%8.3f' % np.exp(BrCaLR.coef_[0,i]))


# Plotting the logistic regression curve
plotX = np.sort(X_train, axis=0)
plotY = 1/(1+np.exp(-(BrCaLR.intercept_[0] + plotX*BrCaLR.coef_[0,0])))
plt.plot(plotX, plotY,'k-')
plt.xlabel(featureNames[0])
plt.ylabel('Predicted probability')
plt.show()


# Classification on the testing data
y_pred = BrCaLR.predict(X_test)
y_prob = BrCaLR.predict_proba(X_test)

# Confusion matrix
print(confusion_matrix(y_test,y_pred))

# classification report
print(classification_report(y_test, y_pred, target_names=targetNames))
