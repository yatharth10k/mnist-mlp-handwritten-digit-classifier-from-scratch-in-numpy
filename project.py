import numpy as np
from sklearn.datasets import fetch_openml
import matplotlib.pyplot as plt

# =============================================================
# 1. Data
# =============================================================
def load_mnist():
    """
    Returns X_train (784, 60000), labels_train (60000,), X_test (784, 10000), labels_test (10000,)
    Pixels scaled to [0, 1].

    Loading options (neither uses an ML framework for the model itself):
      - sklearn.datasets.fetch_openml('mnist_784', as_frame=False)
      - download the raw IDX files and parse them with np.frombuffer
    """
    # TODO
    X, y = fetch_openml('mnist_784', version=1, as_frame=False, return_X_y=True, parser='liac-arff')
    X=X/255
    y=y.astype(int)
    X_train, X_test=X[:60000].T, X[60000:].T
    labels_train, labels_test=y[:60000], y[60000:]
    return X_train, labels_train, X_test, labels_test



def one_hot(labels, num_classes=10):
    """(N,) integer labels -> (num_classes, N) one-hot matrix (column i is image i's label)."""
    # TODO
    myvec=np.zeros((num_classes, labels.shape[0]))
    vec=np.arange(labels.shape[0])
    myvec[labels, vec]=1
    return myvec


# =============================================================
# 2. Activations
# =============================================================
def sigmoid(z):
    """Element-wise sigmoid."""
    # TODO
    return 1/(1+np.exp(-z))


def softmax(z):
    """
    z (10, 1) -> probabilities (10, 1) that sum to 1.
    """
    # TODO
    z=z - np.max(z)
    myvec=np.exp(z)
    their_sum=np.sum(myvec)
    myvec=myvec/their_sum
    return myvec

    
# =============================================================
# 3. The network
# =============================================================
class NeuralNetwork:
    def __init__(self, n_in=784, n_hidden=128, n_out=10, seed=0):
        """
        Create self.params = {"W1", "b1", "W2", "b2"} with shapes
            W1 (128, 784), b1 (128, 1)
            W2 (10, 128),  b2 (10, 1)
        """
        # TODO
        rng = np.random.default_rng(seed)
        self.params={
            "W1":rng.standard_normal((n_hidden, n_in)) * 0.01,
            "b1":np.zeros((n_hidden, 1)),
            "W2":rng.standard_normal((n_out, n_hidden)) * 0.01,
            "b2":np.zeros((n_out, 1))
        }
        self.cache={}


    def forward(self, x):
        """
        x (784, 1) -> a2 (10, 1)
            z1 = W1 x + b1,  a1 = sigmoid(z1)
            z2 = W2 a1 + b2, a2 = softmax(z2)
        Save z1, a1, a2 in self.cache
        """
        # TODO
        z1=self.params["W1"]@x + self.params["b1"]
        a1=sigmoid(z1)
        z2=self.params["W2"]@a1 + self.params["b2"]
        a2=softmax(z2)
        self.cache["z1"], self.cache["a1"], self.cache["z2"], self.cache["a2"]=z1, a1, z2, a2
        return a2



    def loss(self, a2, y):
        """
        Cross-entropy for one image: L = -sum(y * log(a2))  (a single float).
        """
        # TODO
        L=-np.sum(y*np.log(a2 + 1e-12))
        return L


    def backward(self, x, y):
        """
        Use self.cache from the last forward() call.
        Return grads = {"W1", "b1", "W2", "b2"}, each with the SAME shape as its param.
        equations:
            delta2 = a2 - y                                   (10, 1)
            dW2 = delta2 @ a1.T                               (10, 128)
            db2 = delta2                                      (10, 1)
            delta1 = (W2.T @ delta2) * a1 * (1 - a1)          (128, 1)
            dW1 = delta1 @ x.T                                (128, 784)
            db1 = delta1                                      (128, 1)
        """
        # TODO
        delta2=self.cache["a2"]-y
        dW2=delta2@self.cache["a1"].T
        db2=delta2
        delta1=self.params["W2"].T@delta2*self.cache["a1"]*(1-self.cache["a1"])
        dW1=delta1@x.T
        db1=delta1
        grads={"W1":dW1, "b1":db1, "W2":dW2, "b2":db2}
        return grads



    def update(self, grads, lr):
        """Gradient descent step: param = param - lr * grad, for every param."""
        # TODO
        for key in self.params:
            self.params[key]=self.params[key]-lr*grads[key]
        return



    def predict(self, x):
        """Return the predicted digit (an int) for one image: argmax of a2."""
        # TODO
        val=self.forward(x)
        return np.argmax(val)


# =============================================================
# 4. Evaluation and debugging
# =============================================================
def accuracy(model, X, labels):
    """
    Loop over every image (column) in X, predict it, compare with its label.
    Return the fraction correct.
    """
    # TODO
    count=0
    images=X.shape[1]
    for i in range(images):
        output=model.predict(X[:, i:i+1])
        if output==labels[i]:
            count+=1
    return count/images



def gradient_check(model, x, y, eps=1e-5, n_checks=10):
    """
    Use ONE image. For each param, pick n_checks random entries and compare:
        analytic  = grads from backward()
        numerical = (L(theta + eps) - L(theta - eps)) / (2 * eps)
    Print relative error |a - n| / max(|a| + |n|, 1e-12).
    """
    # TODO
    put=model.forward(x)
    grads=model.backward(x, y)
    rng=np.random.default_rng(0)
    arr=[]
    for key in model.params:
        rows, cols=model.params[key].shape
        worst=0
        for _ in range(n_checks):
            i=rng.integers(rows)
            j=rng.integers(cols)
            oldkey=model.params[key][i, j]
            model.params[key][i, j]=oldkey+eps
            L_plus=model.loss(model.forward(x), y)
            model.params[key][i, j]=oldkey-eps
            L_minus=model.loss(model.forward(x), y)
            model.params[key][i, j]=oldkey
            derivative=(L_plus-L_minus)/(2*eps)
            grad_derv=grads[key][i, j]
            reltv=abs(derivative-grad_derv)/max(1e-12, (abs(derivative) + abs(grad_derv)))
            worst=max(reltv, worst)
        arr.append(worst)
    return arr



# =============================================================
# 5. Training
# =============================================================
def train(model, X_train, Y_train, X_test, labels_test, epochs=5, lr=0.1):
    """
    Each epoch:
        make a random order of the image indices (np.random.permutation)
        for each index i in that order:
            x = X_train[:, i:i+1],  y = Y_train[:, i:i+1]
            forward -> backward -> update
            add this image's loss to a running total
        print average training loss and test accuracy
    """
    # TODO
    losses=[]
    accurc=[]
    for epoch in range(epochs):
        print(f"epoch number: {epoch+1} \n")
        n=X_train.shape[1]
        order=np.random.permutation(n)
        total_loss=0
        for i in order:
            x, y=X_train[:, i:i+1], Y_train[:, i:i+1]
            a2=model.forward(x)
            loss=model.loss(a2, y)
            total_loss+=loss
            grad=model.backward(x, y)
            model.update(grad, lr)
        print("total loss: ", total_loss/n, "\n")
        acc=accuracy(model, X_test, labels_test)*100
        print("accuracy: ", acc, "% \n")
        losses.append(total_loss/n)
        accurc.append(acc)
        lr*=0.5
    return losses, accurc, acc


if __name__ == "__main__":
    
    #importing data
    X_train, labels_train, X_test, labels_test = load_mnist()
    model = NeuralNetwork()
    Y_train = one_hot(labels_train)


    #printing losses and accuracies
    losses, accurc, final_acc=train(model, X_train, Y_train, X_test, labels_test, 5, 0.1)
    np.savez("weights.npz", **model.params)
    print("final accuracy: ", final_acc, "% \n")


    #plotting losses and accuracies
    epochs = range(1, len(losses) + 1)      
    plt.plot(epochs, losses, marker='o')    
    plt.xlabel("Epoch")
    plt.ylabel("Average training loss")
    plt.title("Training loss")
    plt.savefig("loss.png")                 
    plt.show()

    epochs = range(1, len(losses) + 1)
    plt.plot(epochs, accurc, marker='o')
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy")
    plt.savefig("Accuracy.png")              
    plt.show()