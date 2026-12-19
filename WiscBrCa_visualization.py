import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import KBinsDiscretizer



# loading the data, creating binary target
bunch = load_breast_cancer(as_frame=True)
BrCaData = bunch.frame
BrCaData['Malignant'] = 1 - BrCaData.target    # Binary variable of malignancy
                                               # 0: benign
                                               # 1: malignant
# data for logistic regression
X = np.array(BrCaData['worst radius'])         # focus on the feature worst radius
X = X.reshape(-1,1)                            # reshape as a column vector
y = np.array(BrCaData.Malignant)               # target is the binary indicator of malignancy
featureNames = ['worst radius']
targetNames = ['Benign','Malignant']


# split X into quadrants
discretizer = KBinsDiscretizer(n_bins=4, encode='ordinal', strategy='quantile')
X_quartiles = discretizer.fit_transform(X)
X_bin_edges = discretizer.bin_edges_[0]

# Pie chart with everything
y_class, y_counts = np.unique(y, return_counts=True)
pie_colors = ['palegreen', 'lightcoral']
plt.figure(figsize=[4,3])
plt.subplot(1,1,1)
plt.pie(y_counts, labels=targetNames, autopct='%1.1f%%', 
        colors=pie_colors, startangle=90,
        textprops={
        'fontsize': 12,
        'family': 'sans-serif',
        })
plt.title('Diagnosis\n(all samples)', fontfamily='sans-serif', fontsize=16)
plt.subplots_adjust(top=0.80, bottom=0.025)
plt.savefig('pie_overall.png', dpi=300)
plt.show()
