# Learning Curve Analysis – Logistic Regression (Telecom Churn)

## Overview

In this project, I used `sklearn.model_selection.learning_curve` to diagnose whether a Logistic Regression model on the telecom churn dataset is suffering from high bias or high variance.

The goal was not just to measure performance, but to understand:

- Would collecting more data help?
- Would increasing model complexity help?
- Is the model limited by its capacity?

---

## Why I Used F1 Score (Not Accuracy)

The telecom churn dataset is imbalanced (fewer customers churn compared to those who stay).  

If we used accuracy, the model could predict "no churn" most of the time and still appear to perform well.

To better evaluate performance on the minority class (churned customers), I used **F1 score**, which balances precision and recall.

---

## What the Learning Curve Shows

From the plot:

- The training F1 score starts higher when the dataset is small.
- As the training size increases, the training score decreases.
- The validation F1 score increases slightly, then flattens.
- Both curves converge around a relatively low F1 score (~0.35–0.38).
- The gap between training and validation becomes small at larger dataset sizes.

---

## Diagnosis: High Bias (Underfitting)

The model is primarily suffering from **high bias (underfitting)**.

Why?

- Both training and validation scores converge.
- They converge at a relatively low value.
- The gap between them becomes small.
- The validation curve flattens instead of improving significantly.

This pattern indicates that the model is too simple to capture the underlying structure of the data.

---

## Would Collecting More Data Help?

Probably not much.

Since both curves flatten and converge at a low score, the model appears to be limited by its capacity rather than by the amount of data. Adding more data is unlikely to significantly improve validation performance.

---

## Would Increasing Model Complexity Help?

Yes, most likely.

Logistic Regression is a linear model, and telecom churn behavior may involve nonlinear relationships and interactions between features (for example, tenure × contract type × charges).

Using a more flexible model (such as Random Forest or Gradient Boosting) or adding interaction/polynomial features would likely improve performance.

---

## Recommended Next Step

The next step would be to increase model complexity rather than collect more data. Possible improvements include:

- Trying a more flexible model (e.g., Random Forest)
- Tuning regularization strength

---

## Conclusion

The learning curve analysis shows that the current Logistic Regression model is underfitting the data. The main limitation is model capacity, not data size. Increasing model complexity is the most promising direction for improvement.