# Bank Marketing Model Comparison

Source: `models/experiments.csv`  
Selection metric: `f1`

| model                 |   accuracy |   precision |   recall |     f1 | stage   |
|:----------------------|-----------:|------------:|---------:|-------:|:--------|
| Random Forest (tuned) |     0.8854 |      0.5070 |   0.7561 | 0.6070 | sprint3 |
| Random Forest         |     0.9059 |      0.6800 |   0.3696 | 0.4789 | sprint2 |
| Decision Tree         |     0.8743 |      0.4628 |   0.4641 | 0.4634 | sprint2 |
| Logistic Regression   |     0.8990 |      0.6279 |   0.3365 | 0.4382 | sprint2 |
| SVM                   |     0.9011 |      0.6633 |   0.3147 | 0.4269 | sprint2 |
| Naive Bayes           |     0.8193 |      0.3288 |   0.5227 | 0.4036 | sprint2 |

These results are the recorded Sprint experiment metrics. This report-generation step does not retrain models or change the deployed model.
