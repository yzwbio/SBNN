# -*- encoding: utf-8 -*-
# @Time     :   2023/08/31 21:43:25
# @Author   :   Yizheng Wang
# @E-mail   :   wyz020@126.com
# @Function :   None

import torch
import torch.nn as nn
import torch.optim as optim
from utils._mini_tools import *
from utils._set_seed import set_global_seed
from utils._evaluate import evaluate_metrics
from utils._logger import Logger
from torch.utils.data import DataLoader, TensorDataset, random_split
import os
from models.model import *
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor


def train(task_index, config_index, cs_num, fre):

    #------------ 初始化日志 ------------#
    log = Logger(task_index)

    #------------ 获取时间 ------------#
    now = datetime.now().strftime('%Y_%m%d_%H%M_%S')
    os.makedirs('checkpoints/%s/%s' %(task_index, now))

    #------------ 设置随机数种子 ------------#
    set_global_seed()

    #------------ 从yaml文件中读取配置文件 ------------#
    hyperparameter = read_yaml('configs/config_%s.yaml'%config_index)
    fc_output_dim = hyperparameter['fc_output_dim']
    encoder_nhead = hyperparameter['encoder_nhead']
    encoder_feedforward_dim = hyperparameter['encoder_feedforward_dim']
    encoder_layers_num = hyperparameter['encoder_layers_num']
    cls_hidden_dim = hyperparameter['cls_hidden_dim']
    dropout_rate = hyperparameter['dropout_rate']
    epochs = hyperparameter['epochs']
    batch_size = hyperparameter['batch_size']
    learning_rate = hyperparameter['learning_rate']
    weight_decay = hyperparameter['weight_decay']
    class_num = hyperparameter['class_num']
    
    #------------ 加载GPU设备并打印 ------------#
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    #------------ 加载共识权重 ------------#
    left_consensus_weight = np.load('datasets/%s/2_consensus_weight/left_consensus_weight_num=%s_fre=%s.npy'%(task_index, cs_num, fre))
    right_consensus_weight = np.load('datasets/%s/2_consensus_weight/right_consensus_weight_num=%s_fre=%s.npy'%(task_index, cs_num, fre))
    left_consensus_weight = torch.tensor(left_consensus_weight, dtype=torch.float32).to(device)
    right_consensus_weight = torch.tensor(right_consensus_weight, dtype=torch.float32).to(device)

    #------------ 加载训练数据 ------------#
    train_left_feature_list = np.load('datasets/%s/3_features/train_left_feature_num=%s_fre=%s.npy'%(task_index, cs_num, fre))
    train_right_feature_list = np.load('datasets/%s/3_features/train_right_feature_num=%s_fre=%s.npy'%(task_index, cs_num, fre))

    sam_left_len = train_left_feature_list.shape[2]
    sam_right_len = train_right_feature_list.shape[2]

    train_features_list = np.concatenate((train_left_feature_list, train_right_feature_list), axis=2)
    reshaped_train_features_list = np.transpose(train_features_list, (0, 2, 1))
    train_data = torch.tensor(reshaped_train_features_list, dtype=torch.float32)
    sam_cs_num = train_data.shape[2]
    train_labels = torch.tensor(read_label_txt('datasets/%s/train_label.txt'%task_index))
    train_dataset = TensorDataset(train_data, train_labels)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)


    # ------------ 加载测试数据 ------------#
    test_left_feature_list = np.load('datasets/%s/3_features/test_left_feature_num=%s_fre=%s.npy'%(task_index, cs_num, fre))
    test_right_feature_list = np.load('datasets/%s/3_features/test_right_feature_num=%s_fre=%s.npy'%(task_index, cs_num, fre))
    test_features_list = np.concatenate((test_left_feature_list, test_right_feature_list), axis=2)
    reshaped_test_features_list = np.transpose(test_features_list, (0, 2, 1))
    test_data = torch.tensor(reshaped_test_features_list, dtype=torch.float32)
    test_labels = torch.tensor(read_label_txt('datasets/%s/test_label.txt'%task_index))
    test_dataset = TensorDataset(test_data, test_labels)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    #------------ 定义模型 ------------#      
    model = TransformerNewAttention(left_consensus_weight=left_consensus_weight,
                                    right_consensus_weight=right_consensus_weight,
                                    sam_left_len=sam_left_len,
                                    sam_right_len=sam_right_len,
                                    sam_cs_num=sam_cs_num,
                                    fc_output_dim=fc_output_dim,
                                    encoder_nhead=encoder_nhead,
                                    encoder_layers_num=encoder_layers_num,
                                    encoder_feedforward_dim=encoder_feedforward_dim,
                                    cls_hidden_dim=cls_hidden_dim,
                                    dropout_rate=dropout_rate,
                                    class_num=class_num
                                    ).to(device)

    criterion = nn.CrossEntropyLoss()  # 定义损失函数
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)  # 定义Adam优化器

    #------------ 训练阶段 ------------#
    best_acc = 0.0
    for epoch in range(epochs):
        # 训练阶段 
        model.train()
        total_train_loss = 0.0  
        for batch_data, batch_labels in train_loader:
            batch_data, batch_labels = batch_data.to(device), batch_labels.to(device)  # 确保数据也在GPU上
            outputs = model(batch_data.to(device))  # 前向传播
            loss = criterion(outputs, batch_labels.to(device))  # 计算损失
            optimizer.zero_grad()  # 反向传播和优化
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()  # 更新总的训练损失
        avg_train_loss = total_train_loss / len(train_loader)  # 计算平均训练损失        

    #------------ 测试阶段 ------------#
        model.eval()

        all_predicted_labels = []
        all_true_labels = []

        with torch.no_grad():
            for batch_data, batch_labels in test_loader:
                batch_data, batch_labels = batch_data.to(device), batch_labels.to(device)
                outputs = model(batch_data)
                predicted_labels = torch.argmax(outputs, dim=1)
                all_predicted_labels.extend(predicted_labels.cpu().numpy())
                all_true_labels.extend(batch_labels.cpu().numpy())


            SN, SP, ACC, MCC = evaluate_metrics(all_true_labels, all_predicted_labels)

            formatted_epoch = "{:0>2d}".format(epoch+1)
            formatted_SN = "{:.4f}".format(round(SN, 4))
            formatted_SP = "{:.4f}".format(round(SP, 4))
            formatted_ACC = "{:.4f}".format(round(ACC, 4))
            formatted_MCC = "{:.4f}".format(round(MCC, 4))

            if ACC >= best_acc:
                best_acc = ACC
                print(f"[Epoch]{formatted_epoch} [SN]{formatted_SN} [SP]{formatted_SP} \033[92m[ACC]{formatted_ACC}\033[0m [MCC]{formatted_MCC}")
                log.write(f"[Epoch]{formatted_epoch} [SN]{formatted_SN} [SP]{formatted_SP} [ACC]{formatted_ACC}↑[MCC]{formatted_MCC}")
            else:
                print(f"[Epoch]{formatted_epoch} [SN]{formatted_SN} [SP]{formatted_SP} [ACC]{formatted_ACC} [MCC]{formatted_MCC}")
                log.write(f"[Epoch]{formatted_epoch} [SN]{formatted_SN} [SP]{formatted_SP} [ACC]{formatted_ACC} [MCC]{formatted_MCC}")

    print('Best ACC:', best_acc)

    log.write('model: ', model)
    log.write('hyperparameter: ', hyperparameter)

    log.write_to_top(best_acc)

    log.add_suffix('c%s'%config_index)
    log.add_suffix("{:.4f}".format(round(best_acc, 4)))
    log.close()



if __name__ == "__main__":
    
    #-------- Hyperparameter Setting Area--------#
    task_index_list = [9101]
    config_index_list = [62]
    #--------------------------------------------#
    

    for task_index in task_index_list:
        for config_index in config_index_list:
            try:
                train(task_index, config_index, 100, 0.1)
            except Exception as e:
                print(f"Error encountered for task_index {task_index} and config_index {config_index}: {e}")
                continue
