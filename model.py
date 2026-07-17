from sklearn.linear_model import LinearRegression
import pandas as pd 
import numpy as np 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler 
import  matplotlib.pyplot as plt 


model = LinearRegression() 
df = pd.read_csv('Salary_dataset.csv') 
print(df.isna().sum()) # no unwated data
df.drop(columns=['Unnamed: 0'] , inplace=True ) 
print(df.head())  
x=np.array(df['YearsExperience']).reshape(-1,1) # to make it as a 2d array 
y =np.array(df['Salary']).reshape(-1,1)
X_train,X_test,Y_train,Y_test = train_test_split(x,y)

#ploting the data
plt.scatter(df['YearsExperience'],df['Salary'],label='actuall data') 

plt.xlabel('YearsExperience')
plt.ylabel('Salary')
plt.title('YearsExperience  VS Salary')

#model training
model.fit(X_train,Y_train) 

plt.plot(X_train,model.predict(X_train),color='red',label='predection line')
plt.legend() #to show the labels of each
plt.show()
#ploting the linear line that we got and the features that we have 