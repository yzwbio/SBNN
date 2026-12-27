# -*- encoding: utf-8 -*-
# @Time     :  2024/02/29 20:27:03
# @Author   :  Yizheng Wang
# @E-mail   :  wyz020@126.com
# @Function :  None

import numpy as np
import subprocess
import os

def create_folder(folder_path):
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

def generate_consensus_sequences(task_num, consensus_sequences_num, frequency):
    command_list = []
    consensus_sequences_folder_name = f"{task_num}/1_consensus_sequences/num={consensus_sequences_num}_fre={frequency}"
    create_folder(consensus_sequences_folder_name)
    
    command_list.append(
        f"abpoa {task_num}/0_splited_sequences/train_pos_left.fasta "
        f"-d {consensus_sequences_num} -q {frequency} "
        f">{consensus_sequences_folder_name}/train_pos_left_cs.fasta"
    )
    command_list.append(
        f"abpoa {task_num}/0_splited_sequences/train_pos_right.fasta "
        f"-d {consensus_sequences_num} -q {frequency} "
        f">{consensus_sequences_folder_name}/train_pos_right_cs.fasta"
    )
    command_list.append(
        f"abpoa {task_num}/0_splited_sequences/train_neg_left.fasta "
        f"-d {consensus_sequences_num} -q {frequency} "
        f">{consensus_sequences_folder_name}/train_neg_left_cs.fasta"
    )
    command_list.append(
        f"abpoa {task_num}/0_splited_sequences/train_neg_right.fasta "
        f"-d {consensus_sequences_num} -q {frequency} "
        f">{consensus_sequences_folder_name}/train_neg_right_cs.fasta"
    )
    
    for com in command_list:
        subprocess.run(com, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

if __name__ == "__main__":

    #-------- Hyperparameter Setting Area--------#
    task_num_list = list(range(9101, 9119)) + list(range(9201, 9219)) + list(range(9301, 9319)) + list(range(9401, 9419))
    #--------------------------------------------#
    for i in [100]:
        for j in [0.1]:
            for task_num in task_num_list:
                generate_consensus_sequences(task_num, consensus_sequences_num=i, frequency=j)
