from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import pickle

app = FastAPI()

model , scaler = pickle.load(open("House_Price_Prediction.pkl" , "rb"))

class House(BaseModel):
    Sqrt_fit : int
    Room : int

@app.post("/Predict")
def Predict(data : House):
    input_data = np.array([[data.Sqrt_fit , data.Room]])
    input_scaler = scaler.transform(input_data)
    Price = model.predict(input_scaler)

    return {
        "Model" : "knn",
        "Sqrt_fit" : data.Sqrt_fit,
        "Room" : data.Room,
        "Prediction" : int(Price[0])
    }

