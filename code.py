#IMPLEMENTATION OF SINGLE LAYER NEURAL NETWORK

#Built a 1-layer network that predicts whether a tumour is malignant or benign from 30 measurements. It's a learning exercise on a classic dataset, not a medical tool.


import numpy as np
import time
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

#Implemented using for loop , from very scratch


def for_loop_training(x,y,w,b,iteration):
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



#implemented using vectorization


def vect_training(x,y,w,b,iteration):
    m,n = x.shape
    for it in range(iteration):     #iteration or epoch
        z = np.dot(x,w) + b         #forward
        y_hat = sigmoid(z)
        error = y_hat - y
        dw = np.dot(x.T,error)/m    #avg gradient
        db = np.mean(error)
        w = w - (alpha*dw)          #updating w
        b = b- (alpha*db)           #updating b
        if it % 100 == 0:
            print(f"Iteration : {it} loss :  {loss(y, sigmoid(x @ w + b)):.2f}")    

    return w , b


tosl = time.time()

final_w_loop , final_b_loop = for_loop_training(X_train , y_train,w,b, 1000)

toel = time.time()

time_of_loop = toel-tosl



w = np.zeros(X_train[0].shape)
b = 0


tos = time.time()

final_w_vect , final_b_vect = vect_training(X_train , y_train,w,b, 1000)

toe = time.time()

time_of_vect = toe - tos

print(f"Final w_loop : {final_w_loop}\nFinal b_loop: {final_b_loop}")



print(f"Final w_vect : {final_w_vect}\nFinal b_vect: {final_b_vect}")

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



y_pred_loop = predict(X_test,final_w_loop,final_b_loop)

y_pred_vect = predict(X_test,final_w_vect,final_b_vect)

score_loop = accuracy_score(y_pred_loop,y_test)

score_vect = accuracy_score(y_pred_vect,y_test)

print(f"score_loop: {score_loop*100:.2f}%\nscore_vect : {score_vect*100:.2f}%")

print(f"Time taken by loop: {time_of_loop:.2f}s\nTime taken by vect: {time_of_vect:.2f}s")

missed_loop = np.sum((y_test == 0) & (y_pred_loop == 1))
print("malignant predicted as benign in loop:", missed_loop)

missed_vect = np.sum((y_test == 0) & (y_pred_vect == 1))
print("malignant predicted as benign in vect:", missed_vect)