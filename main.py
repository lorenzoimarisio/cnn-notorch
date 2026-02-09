# 28 x 28 images = 784 pixels -> matrix
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
# from numpy.ma.core import argmax

data = pd.read_csv("train.csv")
print(data.head())
m,n = data.shape # assign amount of rows (examples) and features (+1)
print(f"{m}, {n}")
data = np.array(data)
np.random.shuffle(data)

# separate the data
data_dev = data[0:1000].T
Y_dev = data_dev[0] # label
x_dev = data_dev[1:n] # features, which pixel is active or not
x_dev = x_dev / 255

data_train = data[1000:m].T
Y_train = data_train[0] # label
x_train = data_train[1:n] # features
x_train = x_train/ 255

# x_train contiene colonne con tutti i risultati dei pixel
print(x_train[:, 0].shape)

# initialize parameters
def init_params():
    W1 = np.random.randn(10, 784) * 0.01 # weights 10x784
    b1 = np.random.randn(10, 1) * 0.01 # bias 10x1
    W2 = np.random.randn(10, 10) * 0.01 # second set of weights 10x10
    b2 = np.random.randn(10, 1) *0.01 # bias
    return W1, b1, W2, b2

def ReLU(Z): # activation function
    return np.maximum(0, Z) # element wise operation

def softmax(Z): # classification function
    return np.exp(Z) / sum(np.exp(Z))
    #exp_shifted = np.exp(Z - np.max(Z, axis=0, keepdims=True))
    #return exp_shifted / np.sum(exp_shifted, axis=0, keepdims=True)

def forward(W1, b1, W2, b2, x): # define the forward pass in the network
    Z1 = W1.dot(x) + b1
    A1 = ReLU(Z1)
    Z2 = W2.dot(A1) + b2
    A2 = softmax(Z2)
    return Z1, A1, Z2, A2

def one_hot(Y): # one hot encoding per i label
    one_hot_Y = np.zeros((Y.size, Y.max() + 1)) # matrice di dim coerente
    one_hot_Y[np.arange(Y.size), Y] = 1 # np.arange(Y.size) crea array da 0 a m, dice quale riga sta accedendo (continua sotto)
    # Y invece ci da quale colonna sto accedendo (contiene i label) e setta per ogni riga in quella precisa colonna il valore 1 (one hot encoding)
    one_hot_Y = one_hot_Y.T # each colunm an example
    return one_hot_Y

def deriv_ReLU(Z):
    return Z > 0

def back_prop(Z1, A1, Z2, A2, W2, x, Y):
    m = Y.size # to average gradients
    one_hot_y = one_hot(Y) # one hot encoding dei labels per avere stessa dim dell'output della rete
    dZ2 = A2 - one_hot_y # quanto si è sbagliata la previsione (output layer)
    dW2 = 1/m * dZ2.dot(A1.T) # gradiente loss rispetto a W2
    db2 = 1/m * np.sum(dZ2) # gradiente loss rispetto a b2
    dZ1 = W2.T.dot(dZ2) * deriv_ReLU(Z1) # propago l'errore attraverso la funzione di attivazione
    dW1 = 1/m * dZ1.dot(x.T) # gradiente loss rispetto a W1
    db1 = 1 / m * np.sum(dZ1) # gradiente loss rispetto a b1

    return dW1, db1, dW2, db2


def update_param(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha):
    W1 = W1 - alpha* dW1
    b1 = b1 - alpha * db1
    W2 = W2 - alpha * dW2
    b2 = b2 - alpha * db2
    return W1, b1, W2, b2

def get_pred(A2):
    return np.argmax(A2, 0)

def get_accuracy(predictions, Y):
    return np.sum(predictions == Y) / Y.size

def grad_descent(x, y, iterations, alpha):
    W1, b1, W2, b2 = init_params()

    for i in range(iterations):
        Z1, A1, Z2, A2 = forward(W1, b1, W2, b2, x)

        dW1, db1, dW2, db2 = back_prop(Z1, A1, Z2, A2, W2, x, y)

        W1, b1, W2, b2 = update_param(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha)

        if i % 50 == 0:
            print("Accuracy:",get_accuracy(get_pred(A2), y))

    return W1, b1, W2, b2

W1, b1, W2, b2 = grad_descent(x_train, Y_train, 500, 0.1)


def make_predictions(X, W1, b1, W2, b2):
    _, _, _, A2 = forward(W1, b1, W2, b2, X)
    predictions = get_pred(A2)
    return predictions


def test_prediction(index, W1, b1, W2, b2):
    current_image = x_train[:, index, None]
    prediction = make_predictions(x_train[:, index, None], W1, b1, W2, b2)
    label = Y_train[index]
    print("Prediction: ", prediction)
    print("Label: ", label)

    current_image = current_image.reshape((28, 28)) * 255
    plt.gray()
    plt.imshow(current_image, interpolation='nearest')
    plt.show()


test_prediction(0, W1, b1, W2, b2)
test_prediction(1, W1, b1, W2, b2)
test_prediction(2, W1, b1, W2, b2)
test_prediction(3, W1, b1, W2, b2)


dev_predictions = make_predictions(x_dev, W1, b1, W2, b2)
get_accuracy(dev_predictions, Y_dev)






