import numpy as np

class LogisticRegression:
    def __init__(self):
        self.sigmoid = 1
    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))
    def fit(self, X_train, Y_train, batch_size, epochs, lr):
        X = X_train
        y = Y_train
        self.betas = np.zeros((1,len(X[0])+1))
        size = len(X) % batch_size
        runs = len(X)//batch_size
        num_runs = runs if size == 0 else runs+1
        for epoch in range(epochs):
            loss = 0.0
            for run in range(num_runs):
                batch = batch_size if run!=runs else size
                grad = 0.0
                for idx in range(batch):
                    X_withBias = np.concat(([1],X[idx+batch_size*run]))
                    y_pred = self.sigmoid(np.dot(self.betas, X_withBias))
                    loss += y[idx + batch_size*run]*np.log(y_pred) + (1 - y[idx + batch_size*run])*np.log(1 - y_pred)
                    grad += (y_pred - y[idx + batch_size*run])*X_withBias
                self.betas -= lr*grad/batch
            print(f"Epoch:{epoch}, Loss:{loss/len(X)}")