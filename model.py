from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pickle

data = {
    "Sqr_fit" : np.array([25 , 30 , 40 , 50 , 60 , 75 , 100 , 120 , 150 , 200]),
    "Room" : np.array([1 , 1 , 1 , 2 , 2 , 3 , 4 , 6 , 8 , 12]),
    "Price" : np.array([40000 , 45000 , 60000 , 70000 , 80000 , 100000 , 120000 , 150000 , 200000 , 250000])
}

df = pd.DataFrame(data)

x = df[["Sqr_fit" , "Room"]]
y = df["Price"]

x_train , x_test , y_train , y_test = train_test_split(x , y , test_size= 0.2 , random_state= 42)

scaler = MinMaxScaler()
x_train_scaler = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

model = KNeighborsRegressor(n_neighbors= 3)
model.fit(x_train_scaler , y_train)

plt.figure()
plt.scatter(df["Sqr_fit"] , df["Price"])
plt.xlabel("Sqr_fit")
plt.ylabel("Prices")
plt.title("House Price Prediction")
plt.show()

pickle.dump((model , scaler) , open("House_Price_Prediction.pkl" , "wb"))

print("File is successfully created!")
