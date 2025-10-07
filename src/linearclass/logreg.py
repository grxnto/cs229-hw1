import numpy as np
from src.linearclass import util
import matplotlib.pyplot as plt
import os

def main(train_path, valid_path, save_path):
    """Problem: Logistic regression with Newton's Method.

    Args:
        train_path: Path to CSV file containing dataset for training.
        valid_path: Path to CSV file containing dataset for validation.
        save_path: Path to save predicted probabilities using np.savetxt().
    """
    x_train, y_train = util.load_dataset(train_path, add_intercept=True)

    # *** START CODE HERE ***
    # Train a logistic regression classifier
    # Plot decision boundary on top of validation set set
    # Use np.savetxt to save predictions on eval set to save_path as a 1D numpy array

    clf = LogisticRegression()
    clf.fit(x_train, y_train)
    x_valid, y_valid = util.load_dataset(valid_path, add_intercept=True)
    prediction = clf.predict(x_valid)
    util.plot(x_valid, y_valid, clf.theta, "ds1.png")
    np.savetxt(save_path, prediction)

    # *** END CODE HERE ***


class LogisticRegression:
    # In logistic regression setting, Newton's method updates theta := theta - inverse Hessian (gradient of loss function)
    """Logistic regression with Newton's Method as the solver.

    Example usage:
        > clf = LogisticRegression()
        > clf.fit(x_train, y_train)
        > clf.predict(x_eval)
    """
    def __init__(self, step_size=1, max_iter=1000000, eps=1e-5,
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
        """Run Newton's Method to minimize J(theta) for logistic regression.

        Args:
            x: Training example inputs. Shape (n_examples, dim).
            y: Training example labels. Shape (n_examples,).
        """
        # *** START CODE HERE ***
        theta = self.theta
        n = y.shape[0]
        if (theta == None):
            theta = np.zeros(x.shape[1])
        for iter in range(1, self.max_iter):
            # compute h_0 = (1 + exp(-x^T * theta)^-1
            h = 1 / (1 + np.exp(np.dot(-x, theta))) # sigmoid of dot product
            # Compute the gradient
            # x (y - h)
            gradient = np.zeros(x.shape[1])
            for i in range(n):
                gradient += x[i] * (-y[i] + h[i])
            gradient /= n
            # Compute the hessian
            H = (x.T @ np.diag(h*(1-h)) @ x) / n

            # Add perturbation to make it invertible
            # H += self.eps * np.eye(H.shape[0])

            # Update theta
            new = theta - self.step_size * (np.linalg.inv(H) @ gradient)
            
            if (np.linalg.norm(new - theta) <= self.eps):
                break
            theta = new
        self.theta = theta
        # *** END CODE HERE ***

    def predict(self, x):
        """Return predicted probabilities given new inputs x.

        Args:
            x: Inputs of shape (n_examples, dim).

        Returns:
            Outputs of shape (n_examples,).
        """
        # *** START CODE HERE ***
        y = []
        for i in range(0, x.shape[0]):
            # Using the canonical function. Tells you how to get the true output

            h_val = 1 / (1 + np.exp(np.dot(-x[i], self.theta)))
            y.append(int(round(h_val)))
        return y
        # *** END CODE HERE ***

if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    main(train_path=os.path.join(script_dir, 'ds1_train.csv'),
         valid_path=os.path.join(script_dir, 'ds1_valid.csv'),
         save_path=os.path.join(script_dir, 'logreg_pred_1.txt'))
    
    main(train_path=os.path.join(script_dir, 'ds2_train.csv'),
         valid_path=os.path.join(script_dir, 'ds2_valid.csv'),
         save_path=os.path.join(script_dir, 'logreg_pred_2.txt'))

