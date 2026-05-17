import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt
data = pd.read_csv("Social_Network_Ads.csv")
data.head()
x = data.iloc[:,2:4].values
y = data.iloc[:,-1].values
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.25)
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
x_train = sc.fit_transform(x_train)
k = np.sqrt(x_train.shape[0])
k = int(k)
from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors=k)
knn.fit(x_train, y_train)
pred = knn.predict(x_test)
y_pred.shape()
