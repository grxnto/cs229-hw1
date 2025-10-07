import numpy as np
from src.imbalanced import util
from random import random
import os
from src.linearclass.logreg import LogisticRegression

# Character to replace with sub-problem letter in plot_path/save_path
WILDCARD = 'X'
# Ratio of class 0 to class 1
kappa = 0.1

def main(train_path, validation_path, save_path):
    """Problem: Logistic regression for imbalanced labels.

    Run under the following conditions:
        1. naive logistic regression
        2. upsampling minority class

    Args:
        train_path: Path to CSV file containing training set.
        validation_path: Path to CSV file containing validation set.
        save_path: Path to save predictions.
    """
    output_path_naive = save_path.replace(WILDCARD, 'naive')
    output_path_upsampling = save_path.replace(WILDCARD, 'upsampling')

    # *** START CODE HERE ***
    # Part (b): Vanilla logistic regression
    # Make sure to save predicted probabilities to output_path_naive using np.savetxt() as a 1D numpy array
    x_train, y_train = util.load_dataset(train_path, add_intercept=True)
    x_valid, y_valid = util.load_dataset(validation_path, add_intercept=True)
    clf = LogisticRegression()
    clf.fit(x_train, y_train)
    prediction = clf.predict(x_valid)
    TP = 0
    FP = 0
    TN = 0
    FN = 0
    for i in range(len(prediction)):
        if prediction[i] == 1 and y_valid[i] == 1:
            TP += 1
        elif prediction[i] == 0 and y_valid[i] == 1:
            FN += 1
        elif prediction[i] == 1 and y_valid[i] == 0:
            FP += 1
        elif prediction[i] == 0 and y_valid[i] == 0:
            TN += 1
    accuracy1 = float(TP / (TP + FN))
    accuracy0 = float(TN / (TN + FP))
    balanced = 0.5 * (accuracy0 + accuracy1)
    accuracy = (TP + TN) / (TP + TN + FP + FN)
    print(f"The accuracy over validation set: {accuracy}")
    print(f"The balanced accuracy over validation set: {balanced}")
    print(f"The accuracy for two classes A0 and A1 over validation set: {accuracy0, accuracy1}")
    util.plot(x_valid, y_valid, clf.theta, "img1")
    np.savetxt(output_path_naive, prediction)


    # Part (d): Upsampling minority class
    # Make sure to save predicted probabilities to output_path_upsampling using np.savetxt() as a 1D numpy array
    # Repeat minority examples 1 / kappa times

    x_train_reweighted = []
    y_train_reweighted = []

    
    for i in range(len(y_train)):
        # negative examples once
        if y_train[i] == 0:
            x_train_reweighted.append(x_train[i])
            y_train_reweighted.append(y_train[i])
        # positive examples 1/kappa times
        else:
            for j in range(int(1 / kappa)):  
                x_train_reweighted.append(x_train[i])
                y_train_reweighted.append(y_train[i])

    x_train_reweighted = np.array(x_train_reweighted)
    y_train_reweighted = np.array(y_train_reweighted)
    
    clf = LogisticRegression()      
    clf.fit(x_train_reweighted, y_train_reweighted)
    prediction = clf.predict(x_valid)
    TP = FP = FN = TN = 0
    for i in range(len(prediction)):
        if prediction[i] == 1 and y_valid[i] == 1:
            TP += 1
        elif prediction[i] == 0 and y_valid[i] == 1:
            FN += 1
        elif prediction[i] == 1 and y_valid[i] == 0:
            FP += 1
        elif prediction[i] == 0 and y_valid[i] == 0:
            TN += 1
    accuracy1 = float(TP / (TP + FN))
    accuracy0 = float(TN / (TN + FP))
    balanced = 0.5 * (accuracy0 + accuracy1)
    accuracy = (TP + TN) / (TP + TN + FP + FN)
    print(f"The accuracy over validation set: {accuracy}")
    print(f"The balanced accuracy over validation set: {balanced}")
    print(f"The accuracy for two classes A0 and A1 over validation set: {accuracy0, accuracy1}")
    util.plot(x_valid, y_valid, clf.theta, "img2")
    np.savetxt(output_path_upsampling, prediction)

    # *** END CODE HERE

if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    main(train_path=os.path.join(script_dir, 'train.csv'),
         validation_path=os.path.join(script_dir, 'validation.csv'),
         save_path=os.path.join(script_dir, 'imbalanced_X_pred.txt'))
