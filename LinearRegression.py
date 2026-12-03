import math
import numpy as np

class LinearRegression_1D: # use this function when data size is 1Dim and size smaller than 10k
    def __init__(self):
        self.slope, self.constant = 0, 0
    def fit(self, x_train, y_train):
        if type(x_train) == [float, int] or len(x_train)==1:
            if len(x_train)==1:
                x_train = x_train[0]
                y_train = y_train[0]
            self.slope = y_train/x_train if x_train != 0 else 1
        x_mean = sum(x_train)/len(x_train)
        y_mean = sum(y_train)/len(x_train)
        for i in range(len(x_train)):
            a = x_train[i] - x_mean
            b = y_train[i] - y_mean
            self.slope += a*b
            self.constant += a*a
        self.slope /= self.constant
        self.constant = y_mean - self.slope*x_mean
    def predict(self, x_predict):
        if type(x_predict) == [float, int]:
            return self.slope*x_predict + self.constant
        return [self.slope*item + self.constant for item in x_predict]
    def weights(self):
        return [self.slope, self.constant]

class LinearRegression_nD: # use this function when data size is 1Dim and size smaller than 10k
    def __init__(self):
        a = None
    def fit(self, x_train, y_train):
        for i in range(len(x_train)):
            x_train[i].append(1)
        X = np.array(x_train)
        Y = np.array(y_train)
        X_T = np.transpose(X)
        self.betas = np.linalg.inv(np.matmul(X_T,X))
        self.betas = np.matmul(self.betas, np.matmul(X_T, Y))
    def predict(self, x_predict):
        return np.matmul(self.betas, x_predict)
    def weights(self):
        return self.betas

class LinearRegression_gradDesc:
    def __init__(self):
        self.hello = None
    def fit(self, x_train, y_train, loss_func, grad_func, batch_size, epochs, lr):
        X = np.array(x_train)
        Y = np.array(y_train)
        n, feature_size = len(X),len(X[0])
        batches = math.ceil(n/batch_size)
        self.betas = np.zeros((1,feature_size+1))
        for epoch in range(epochs):
            loss = 0.0
            for batch in range(batches):
                size = n%batch_size if (batch==(batches-1) and n%batch_size!=0) else batch_size
                grad = np.zeros((1,feature_size+1))
                batch_loss = 0.0
                for idx in range(size):
                    i = idx+batch_size*batch
                    X_withBias = np.concatenate([1], X[i])
                    y_pred = float(np.dot(self.betas, X_withBias))
                    batch_loss += loss_func(y_pred, Y[i])
                    grad += grad_func(y_pred, Y[i])*X_withBias
                self.betas -= lr*grad/size
                loss += batch_loss/size
            print(f"Epoch {epoch}, Loss:{loss/batches}")


x_train = [1,2,3]
y_train = [5,8,11] # 3x+2
model = LinearRegression_1D()
model.fit(x_train, y_train)
print(model.predict([7,9])) # output: [23, 31]
print(model.weights()) # [3, 2]