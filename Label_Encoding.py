import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
df =pd.read_csv(r"//home/haseeb/Desktop/sohaib_r/dataset_DS_and_ML-main/Employee data.csv")
print(df.head())

df_copy=df.copy()#ye islia copy data kia hai takay original data me koi change wagera na ho blkay copy data me ham changes karsakay
le=LabelEncoder()
df_copy['gender']=le.fit_transform(df_copy['gender'])
print(df_copy[['id','gender']])

print(df)