#feature scaling ek same range k andar values lakar rakh degi 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler,MinMaxScaler
from sklearn.model_selection import train_test_split

df={
    'Study_Hours':[1,3,5,7,8],
    "Score":[50,65,74,80,86]
}
data=pd.DataFrame(df)
#1. Standard Scaler

sscaler=StandardScaler()
sscaler_scaled=sscaler.fit_transform(data)
#print(pd.DataFrame(sscaler_scaled,columns=['Study_hours','Score']))
print(sscaler_scaled)
#2.Min Max scaler
minmaxscaler=MinMaxScaler()
smscaler_scaled=minmaxscaler.fit_transform(data)
print(smscaler_scaled)

X=data['Study_Hours']
Y=data['Score']

x_train,x_test,y_train,y_test=train_test_split(X,Y,test_size=0.2,random_state=42)
print("Actual data")
print(data)
print("Training Data")
print(x_train)
print("Test Data")

print(x_test)



