import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
df =pd.read_csv(r"//home/haseeb/Desktop/sohaib_r/dataset_DS_and_ML-main/Employee data.csv")
df_copy=df.copy()
df_onehotencoded=pd.get_dummies(df_copy,columns=['jobcat'],dtype=int)# pd.get_dummiestext column ko small binary numbber me convert krna k lia use hota hai hai
print(df_onehotencoded)