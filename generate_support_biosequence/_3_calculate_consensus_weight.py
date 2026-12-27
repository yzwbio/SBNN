# -*- encoding: utf-8 -*-
# @Time     :  2024/02/29 20:32:18
# @Author   :  Yizheng Wang
# @E-mail   :  wyz020@126.com
# @Function :  None

import numpy as np
import os

def read_cs(file_path):
    with open(file_path, 'r') as f:
        lines = f.readlines()
        odd_lines = [line.strip() for line in lines[0::2]]
        return odd_lines

def create_folder(folder_path):
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

def calculate_consensus_weight(task_num, consensus_sequences_num, frequency):
    consensus_sequences_folder_name = f'{task_num}/1_consensus_sequences/num={consensus_sequences_num}_fre={frequency}'
    cs_left_positve_list = read_cs(f'{consensus_sequences_folder_name}/train_pos_left_cs.fasta')
    cs_left_negative_list = read_cs(f'{consensus_sequences_folder_name}/train_neg_left_cs.fasta')
    cs_right_positve_list = read_cs(f'{consensus_sequences_folder_name}/train_pos_right_cs.fasta')
    cs_right_negative_list = read_cs(f'{consensus_sequences_folder_name}/train_neg_right_cs.fasta')

    cs_left_list = cs_left_positve_list + cs_left_negative_list
    cs_right_list = cs_right_positve_list + cs_right_negative_list

    cs_left_num_list = [len(i.split(',')) for i in cs_left_list]
    cs_right_num_list = [len(i.split(',')) for i in cs_right_list]

    cs_left_weight_list = [i / consensus_sequences_num for i in cs_left_num_list]
    cs_right_weight_list = [i / consensus_sequences_num for i in cs_right_num_list]

    consensus_weight_folder_name = f'{task_num}/2_consensus_weight'
    create_folder(consensus_weight_folder_name)

    np.save(f'{consensus_weight_folder_name}/left_consensus_weight_num={consensus_sequences_num}_fre={frequency}.npy', cs_left_weight_list)
    np.save(f'{consensus_weight_folder_name}/right_consensus_weight_num={consensus_sequences_num}_fre={frequency}.npy', cs_right_weight_list)

if __name__ == "__main__":

    #-------- Hyperparameter Setting Area--------#
    task_num_list = list(range(9101, 9119)) + list(range(9201, 9219)) + list(range(9301, 9319)) + list(range(9401, 9419))
    #--------------------------------------------#
    for i in [100]:
        for j in [0.1]:
            for task_num in task_num_list:
                calculate_consensus_weight(task_num=task_num, consensus_sequences_num=i, frequency=j)
