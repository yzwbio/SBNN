# -*- encoding: utf-8 -*-
# @Time     :  2023/09/05 20:25:26
# @Author   :  Yizheng Wang
# @E-mail   :  wyz020@126.com
# @Function :  None

def evaluate_metrics(true_labels, predictions):
    # print('true_labels:', true_labels)
    # print('predictions:', predictions)
    """
    评估二分类问题的几个关键指标。
    :param predictions: 预测标签列表
    :param true_labels: 真实标签列表
    :return: TPR, TNR, ACC, MCC
    """
    
    # 确保输入的长度相同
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
            
    # 计算各项指标
    TPR = TP / (TP + FN) if TP + FN != 0 else 0
    TNR = TN / (TN + FP) if TN + FP != 0 else 0
    # ACC = (TP + TN) / (TP + TN + FP + FN)
    ACC = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) != 0 else 0
    MCC_numerator = TP * TN - FP * FN
    MCC_denominator = ((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))**0.5
    MCC = MCC_numerator / MCC_denominator if MCC_denominator != 0 else 0
    
    return TPR, TNR, ACC, MCC


if __name__ == "__main__":
    # 测试函数
    predictions = [1, 0, 1, 0, 1]
    true_labels = [1, 0, 0, 1, 1]
    SN, SP, ACC, MCC = evaluate_metrics(predictions, true_labels)
    print("SN:", SN)
    print("SP:", SP)
    print("ACC:", ACC)
    print("MCC:", MCC)
