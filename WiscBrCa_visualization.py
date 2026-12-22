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


# split X into quartiles
discretizer = KBinsDiscretizer(n_bins=4, encode='ordinal', strategy='quantile')
X_quartiles = discretizer.fit_transform(X)
X_bin_edges = discretizer.bin_edges_[0]
binLabel = ['<13', '13-15', '15-18.8', '>18.8']

# Pie chart by quartiles
pie_colors = ['palegreen', 'lightcoral']
plt.figure(figsize=[10,3])
for i in range(4):
     plt.subplot(1,4,i+1)
     iy_class, iy_counts = np.unique(y[X_quartiles.squeeze()==i], return_counts=True)
     plt.pie(iy_counts,
             colors=pie_colors, startangle=90,
             textprops={'fontsize': 12,'family': 'sans-serif',})
     plt.title('Worst radius:\n' +binLabel[i], fontfamily='sans-serif', fontsize=16)

plt.subplots_adjust(top=0.80, bottom=0.025, left=0.025, right=0.975, wspace=0.05)
plt.savefig('pie_quartiles.png', dpi=300)
plt.show()
   

# Preparing data for bar chart
# creating bin centers and edges
bin_width = 2
bin_center = np.arange(8,36,bin_width)
lower_edges = bin_center - (bin_width / 2)
upper_edges = bin_center + (bin_width / 2)
bin_edges = np.append(lower_edges, upper_edges[-1])

# binning the feature
X_binned = np.digitize(X.squeeze(), bin_edges)   # X binned into bins
nBin = len(bin_center)                  # number of bins

# counting targets by class for different bins
y_class = []
y_count = []
for iBin in range(nBin):
      binClass = []
      binCount = []
      sub_y = y[X_binned==iBin+1]
      for iClass in range(2):
            binClass.append(iClass)
            binCount.append(len(sub_y[sub_y==iClass]))
      y_class.append(binClass)
      y_count.append(binCount)

y_array = np.array(y_count)
p_array = y_array / y_array.sum(axis=1, keepdims=True)


# plotting the scakced bar chart first
plt.figure(figsize=[6,4.5])
plt.subplot(1,1,1)
# first, bars for malignant
plt.bar(bin_center, p_array[:,1], width=1.95, color=pie_colors[1])
# second, bars for benigh
plt.bar(bin_center, p_array[:,0], bottom=p_array[:,1], width=1.95, color=pie_colors[0])
plt.xlim(7.0,29)
plt.ylim(0,1)
plt.show()


# spliting the data into training and testing data sets
X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                    test_size=0.33, 
                                                    random_state=0, 
                                                    stratify=y)

# reshaping the feature matrix to a 2D array with 1 column
X_train = X_train.reshape(-1,1)    
X_test = X_test.reshape(-1,1)

# Fitting the logistic regression to the training data
BrCaLR = LogisticRegression()
BrCaLR.fit(X_train,y_train)


# logistic regression curve
plotX = np.sort(X_train, axis=0)
plotY = 1/(1+np.exp(-(BrCaLR.intercept_[0] + plotX*BrCaLR.coef_[0,0])))
plt.plot(plotX, plotY,'k-')
plt.xlabel(featureNames[0])
plt.ylabel('Predicted probability')
plt.show()


# plotting the scakced bar chart first
fig, ax = plt.subplots(figsize=(6,4.5))
# first, bars for malignant
ax.bar(bin_center, p_array[:,1], width=1.95, color=pie_colors[1])
# second, bars for benigh
ax.bar(bin_center, p_array[:,0], bottom=p_array[:,1], width=1.95, color=pie_colors[0])
# overlaying the logistic regression curve
ax.plot(plotX, plotY,'k-', linewidth=8, alpha=0.6)
ax.set_xlim(9,25)
ax.set_xlabel('Worst radius', fontsize=12)
ax.set_ylim(0,1)
ax.set_ylabel('Probability (malignant)', fontsize=12)
ax.set_title('Logistic regression curve\nvs observed probabilities', 
             fontfamily='sans-serif', fontsize=16)
fig.subplots_adjust(top=0.85, bottom=0.15, left=0.15, right=0.95)
plt.savefig('logistic_plot.png', dpi=300)
plt.show()

