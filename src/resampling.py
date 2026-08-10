"""
Resampling strategies for handling class imbalance.
Only apply these to the TRAINING set — never resample your test set,
or your evaluation numbers will be meaningless.
"""
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler


def apply_smote(X_train, y_train, random_state=42):
    smote = SMOTE(random_state=random_state)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    return X_res, y_res


def apply_undersampling(X_train, y_train, random_state=42):
    rus = RandomUnderSampler(random_state=random_state)
    X_res, y_res = rus.fit_resample(X_train, y_train)
    return X_res, y_res
