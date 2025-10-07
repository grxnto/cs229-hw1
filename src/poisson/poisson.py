import numpy as np
from src.poisson import util
import matplotlib.pyplot as plt
import os


def main(lr, train_path, eval_path, save_path):
    """Problem: Poisson regression with gradient ascent.

    Args:
        lr: Learning rate for gradient ascent.
        train_path: Path to CSV file containing dataset for training.
        eval_path: Path to CSV file containing dataset for evaluation.
        save_path: Path to save predictions.
    """
    # Load training set
    x_train, y_train = util.load_dataset(train_path, add_intercept=True)

    # *** START CODE HERE ***
    # Fit a Poisson Regression model
    # Run on the validation set, and use np.savetxt to save outputs to save_path as a 1D numpy array
    clf = PoissonRegression(step_size=lr)
    clf.fit(x_train, y_train)
    x_valid, y_valid = util.load_dataset(eval_path, add_intercept=True)
    prediction = clf.predict(x_valid)

    plt.figure()
    plt.scatter(y_valid, prediction, alpha=0.7)
    plt.xlabel("True counts")
    plt.ylabel("Predicted expected counts")
    plt.title("Poisson Regression: True vs Predicted")
    plt.grid(True)
    plt.savefig("/Users/grantlau/Downloads/ps1/src/poisson/plot.png")
    plt.show()


    # *** END CODE HERE ***


class PoissonRegression:
    """Poisson Regression.

    Example usage:
        > clf = PoissonRegression(step_size=lr)
        > clf.fit(x_train, y_train)
        > clf.predict(x_eval)
    """

    def __init__(self, step_size=1e-5, max_iter=10000000, eps=1e-5,
                 theta_0=None, verbose=True):
        """
        Args:
            step_size: Step size for iterative solvers only.
            max_iter: Maximum number of iterations for the solver.
            eps: Threshold for determining convergence.
            theta_0: Initial guess for theta. If None, use the zero vector.
            verbose: Print loss values during training.
        """
        self.theta = theta_0
        self.step_size = step_size
        self.max_iter = max_iter
        self.eps = eps
        self.verbose = verbose

    def fit(self, x, y):
        """Run gradient ascent to maximize likelihood for Poisson regression.
        Update the parameter by step_size * (sum of the gradient over examples)

        Args:
            x: Training example inputs. Shape (n_examples, dim).
            y: Training example labels. Shape (n_examples,).
        """
        # *** START CODE HERE ***
        # Initialize self.theta to zero vector if it is None
        # Implement gradient ascent loop with convergence check
        # Convergence check: norm smaller than a small value such as 10^−5
        theta = self.theta
        n = y.shape[0]
        if (theta == None):
            theta = np.zeros(x.shape[1])
        for iter in range(1, self.max_iter):
            # Compute the gradient
            # x^(y - exp(theta @ x))
            gradient = np.zeros(x.shape[1])
            for i in range(0, n):
                gradient += x[i] * (y[i] - np.exp(np.dot(theta, x[i])))
            # Update theta
            new = theta + self.step_size * gradient
            print(np.linalg.norm(new - theta))
            if (np.linalg.norm(new - theta) <= self.eps):
                break
            theta = new
        self.theta = theta
        # *** END CODE HERE ***

    def predict(self, x):
        """Make a prediction given inputs x.

        Args:
            x: Inputs of shape (n_examples, dim).

        Returns:
            Floating-point prediction for each input, shape (n_examples,).
        """
        # *** START CODE HERE ***
        y = []
        for i in range(0, x.shape[0]):
            # Using the natural parameter = exp(theta^Tx)
            y.append(np.exp(np.dot(self.theta, x[i])))
        return y
        # *** END CODE HERE ***

if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    main(lr=1e-5,
        train_path=os.path.join(script_dir, 'train.csv'),
        eval_path=os.path.join(script_dir, 'valid.csv'),
        save_path=os.path.join(script_dir, 'poisson_pred.txt'))
