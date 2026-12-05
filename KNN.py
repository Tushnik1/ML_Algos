import numpy as np

class KNN_binary:
    def __init__(self):
        self.hello = None
    def fit(self, x_train, y_train, k):
        self.X = x_train
        self.Y = y_train
        self.K = k
    def manhattan(self, x, y):
        z = (x - y)
        sum = 0
        for i in z:
            sum+= max(z, -z)
        return sum
    def predict(self, x):
        ls = []
        k = self.K
        changed = True
        label = []
        for i in range(len(self.X)):
            d = self.manhattan(self.X[i], x)
            if k>0:
                ls.append(d)
                label.append(self.Y[i])
                k -=1
            else:
                if changed:
                    max_pos = np.argmax(ls)
                    changed = False
                if d<ls[max_pos]:
                    ls[max_pos] = d
                    label[max_pos] = self.Y[i]
                    changed = True
        l = sorted(label)
        return l[len(l)//2 + 1]

model = KNN_binary()
x = np.array([[1],[2],[4],[9],[3],[12],[10],[15]])
y = np.array([[0],[0],[0],[1],[0],[1],[1],[1]])
model.fit(x, y, 3)
print(model.predict([5]))
print(model.predict([20]))