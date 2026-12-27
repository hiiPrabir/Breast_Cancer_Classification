#IMPLEMENTATION OF SINGLE LAYER NEURAL NETWORK

#Built a 1-layer network that predicts whether a tumour is malignant or benign from 30 measurements. It's a learning exercise on a classic dataset, not a medical tool.


import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection  import train_test_split
from sklearn.datasets import load_breast_cancer

print("Breast Cancer Data loading....")

data,target = load_breast_cancer(return_X_y = True)

print("Data loaded!")

print("Spliting data for training and testing....")
X_train, X_test , y_train , y_test = train_test_split(data,target , test_size= 0.2 , random_state=42)

#feature scaling is applied as some features are very large and some are tiny , also without feature scaling , it gives , overflow encountered warning

print("Applying feature scaling....")

mu = X_train.mean(axis=0)
sigma = X_train.std(axis=0)
X_train = (X_train - mu) / sigma
X_test  = (X_test - mu) / sigma 

#activation or sigmoid function

def sigmoid(z):
    return 1/(1+(np.exp(-z)))

#cost function

def loss(y,y_hat):
    eps = 1e-12                          # avoids log(0)
    y_hat = np.clip(y_hat, eps, 1 - eps)
    l = - np.mean(((y*(np.log(y_hat)))  +  ((1-y)*(np.log(1-y_hat)))))
    return l


#Initialized w and b as both 0

w = np.zeros(X_train[0].shape)
b = 0

#Initialized learning rate to 0.01

alpha = 0.01

#training

def training(x,y,w,b,iteration):
    m,n = x.shape
    for it in range(iteration):
        for i in range(m):
            z = 0
            for j in range(n):
                z = z + w[j]*x[i][j]

            z = z + b
            y_hat = sigmoid(z)
            error = (y_hat-y[i])        
            for j in range(n):
                w[j] = w[j] - (alpha*error*x[i][j])         #gradient = error * x [i]
            b = b - (alpha*error)

        if it % 100 == 0:
            print(f"Iteration : {it} loss :  {loss(y, sigmoid(x @ w + b)):.2f}")

    return w , b


final_w , final_b = training(X_train , y_train,w,b, 1000)

print(f"Final w : {final_w}\nFinal b: {final_b}")


def predict(x,w,b):
    y_pred = np.zeros_like(y_test)
    m,n = x.shape
    for i in range(m):
        z = 0
        for j in range(n):
            z = z + (w[j] * x[i][j])
        z = z+b
        y_hat = sigmoid(z)

        if y_hat >= 0.5:
            y_pred[i] = 1
        else:
            y_pred[i]=0

    return y_pred



y_pred = predict(X_test,final_w,final_b)

score = accuracy_score(y_pred,y_test)

print(f"score: {score*100:.2f}%")

missed = np.sum((y_test == 0) & (y_pred == 1))
print("malignant predicted as benign:", missed)