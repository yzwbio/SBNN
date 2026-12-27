# -*- encoding: utf-8 -*-
# @Time     :  2023/09/05 20:25:26
# @Author   :  Yizheng Wang
# @E-mail   :  wyz020@126.com

def evaluate_metrics(true_labels, predictions):
    """Return sensitivity, specificity, accuracy and MCC for binary labels."""
    
    assert len(predictions) == len(true_labels), "The lengths of predictions and true_labels must be the same."
    
    TP = FP = TN = FN = 0
    for pred, true in zip(predictions, true_labels):
        if pred == 1 and true == 1:
            TP += 1
        elif pred == 1 and true == 0:
            FP += 1
        elif pred == 0 and true == 0:
            TN += 1
        elif pred == 0 and true == 1:
            FN += 1
            
    TPR = TP / (TP + FN) if TP + FN != 0 else 0
    TNR = TN / (TN + FP) if TN + FP != 0 else 0
    ACC = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) != 0 else 0
    MCC_numerator = TP * TN - FP * FN
    MCC_denominator = ((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))**0.5
    MCC = MCC_numerator / MCC_denominator if MCC_denominator != 0 else 0
    
    return TPR, TNR, ACC, MCC


if __name__ == "__main__":
    predictions = [1, 0, 1, 0, 1]
    true_labels = [1, 0, 0, 1, 1]
    SN, SP, ACC, MCC = evaluate_metrics(predictions, true_labels)
    print("SN:", SN)
    print("SP:", SP)
    print("ACC:", ACC)
    print("MCC:", MCC)
