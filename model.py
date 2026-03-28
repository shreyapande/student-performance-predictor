import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

data = pd.read_csv('data/student_data.csv')

X = data[['hours', 'attendance']]
y = data['score']

model = LinearRegression()
model.fit(X, y)

pickle.dump(model, open('model.pkl', 'wb'))
