#Data Handling Imports
import pandas as pd
import numpy as np

#Data Preprocessing Imports
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

#Neural Network Imports
import torch
import torch.nn as nn
import torch.nn.functional as F

#Self Defined Neural Network Model
from model import Model

#Graphing Imports
import matplotlib.pyplot as plt

enc = LabelEncoder()
train, test = None, None
model = Model()

#Measure predictions by how far off they are from target
criterion = nn.CrossEntropyLoss()

#Initialize Adam Optimizer. lr (Learning Rate)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

def read_dataset(filepath: str, rand_state: int):
    global train, test

    dataset = pd.read_csv(f"data/{filepath}")
    dataset["Species"] = enc.fit_transform(dataset["Species"])

    train, test = train_test_split(dataset, test_size=0.2, random_state=rand_state)
    

def split_data(df: pd.DataFrame):
    #Seperate Features and Target by column name
    X, y = df.drop(["Id", "Species"], axis=1), df["Species"]

    #Seperate Features and Target by slices
    # X, y = df.iloc[:,:-1], df.iloc[:,-1:]

    categories = df.columns.values
    X = torch.FloatTensor(X.to_numpy())
    y = torch.LongTensor(y.to_numpy())

    return X,y, categories

def train_model(X_train, y_train, epochs = 100):
    global criterion, optimizer

    losses = []

    for i in range(epochs):
        y_pred = model.propagate(X_train)

        loss = criterion(y_pred, y_train)

        losses.append(loss.detach().numpy())

        if i % 10 == 0:
            print(f"Epoch: {i} and loss: {loss}")

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print("END TRAINING\n------------\n")
    return losses

def graph_losses(losses, epochs = 100):
    plt.plot(range(epochs), losses)
    plt.ylabel("loss/error")
    plt.xlabel("Epoch")
    plt.show()

def evaluate(epochs):
    global train
    X, y, categories = split_data(train)
    losses = train_model(X, y, epochs)
    # graph_losses(losses, epochs)
    
    #Save Model
    # torch.save(model, "NeuralNetwork.pt")

def predict():
    global criterion, optimizer

    X, y, categories = split_data(test)
    with torch.no_grad():
        y_eval = model.propagate(X)
        loss = criterion(y_eval, y)
    print(f"Loss: {loss}")

    probs = torch.softmax(y_eval, dim=1)


    correct = 0
    for i in range(len(y_eval)):
        print(f"Expected: {y[i]}  Predicted: {probs[i]*100}")
        if(y[i] == probs[i].argmax()):
            print("Correct")
            correct += 1
        else:
            print("Incorrect")
        print("--------")

    print(f"Total Correct: {correct}")
    return correct
 
if __name__ == "__main__":
    random_state = 11

    torch.manual_seed(random_state)

    read_dataset("iris.csv", random_state)
    evaluate(epochs=120)
    predicted = predict()
    accuracy = (predicted/30)*100
    print(accuracy)


