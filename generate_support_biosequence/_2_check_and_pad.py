# -*- encoding: utf-8 -*-
# @Time     :  2023/11/27 16:49:18
# @Author   :  Yizheng Wang
# @E-mail   :  wyz020@126.com
# @Function :  None 

import numpy as np

def copy_fasta_sequences(input_file, n, y):
    with open(input_file, 'r') as f:
        lines = f.readlines()

    sequences = []
    current_sequence = []
    for line in lines:
        if line.startswith('>'):
            if current_sequence:
                sequences.append(current_sequence)
            current_sequence = [line.strip()]  # 去掉行末的空格
        else:
            current_sequence.append(line.strip())  # 去掉行末的空格
    if current_sequence:
        sequences.append(current_sequence)

    with open(input_file, 'w') as f:
        # 先写入原有的序列
        for sequence in sequences:
            for line in sequence:
                f.write(f"{line}\n")

        # 然后复制并追加指定的序列
        for i, sequence in enumerate(sequences):
            if i == n:
                for _ in range(y):
                    for line in sequence:
                        f.write(f"{line}\n")


def get_sequences_num(filename):
    with open(filename, 'r') as file:
        lines = file.readlines()
    line_count = len(lines)

    return int(line_count / 2)

def read_cs(file_path):
    with open(file_path, 'r') as f:
        lines = f.readlines()
        odd_lines = [line.strip() for line in lines[0::2]]
        return odd_lines

def pad_sequence(task_num, consensus_sequences_num, frequency):
    consensus_sequences_folder_name = f'{task_num}/1_consensus_sequences/num={consensus_sequences_num}_fre={frequency}'

    tpl_filename = f'{consensus_sequences_folder_name}/train_pos_left_cs.fasta'
    tpr_filename = f'{consensus_sequences_folder_name}/train_neg_left_cs.fasta'
    tnl_filename = f'{consensus_sequences_folder_name}/train_pos_right_cs.fasta'
    tnr_filename = f'{consensus_sequences_folder_name}/train_neg_right_cs.fasta'

    tpl_sequences = read_cs(tpl_filename)
    tpr_sequences = read_cs(tpr_filename)
    tnl_sequences = read_cs(tnl_filename)
    tnr_sequences = read_cs(tnr_filename)

    tpl_num = [len(i.split(',')) for i in tpl_sequences]
    tpr_num = [len(i.split(',')) for i in tpr_sequences]
    tnl_num = [len(i.split(',')) for i in tnl_sequences]
    tnr_num = [len(i.split(',')) for i in tnr_sequences]

    tpl_few_num = consensus_sequences_num - len(tpl_num)
    tpr_few_num = consensus_sequences_num - len(tpr_num)
    tnl_few_num = consensus_sequences_num - len(tnl_num)
    tnr_few_num = consensus_sequences_num - len(tnr_num)

    print(f'tpl_few_num: {tpl_few_num}, tpr_few_num: {tpr_few_num}, tnl_few_num: {tnl_few_num}, tnr_few_num: {tnr_few_num}')

    tpl_max_index = tpl_num.index(max(tpl_num))
    tpr_max_index = tpr_num.index(max(tpr_num))
    tnl_max_index = tnl_num.index(max(tnl_num))
    tnr_max_index = tnr_num.index(max(tnr_num))

    copy_fasta_sequences(tpl_filename, tpl_max_index, tpl_few_num)
    copy_fasta_sequences(tpr_filename, tpr_max_index, tpr_few_num)
    copy_fasta_sequences(tnl_filename, tnl_max_index, tnl_few_num)
    copy_fasta_sequences(tnr_filename, tnr_max_index, tnr_few_num)


if __name__ == "__main__":
    #-------- Hyperparameter Setting Area--------#
    task_index_list = list(range(9101, 9119)) + list(range(9201, 9219)) + list(range(9301, 9319)) + list(range(9401, 9419))
    #--------------------------------------------#
    for i in [100]:
        for j in [0.1]:
            for task_num in task_index_list:
                filename = f'{task_num}/1_consensus_sequences/num={i}_fre={j}/'
                tpl = f'{filename}train_pos_left_cs.fasta'
                tpr = f'{filename}train_pos_right_cs.fasta'
                tnl = f'{filename}train_neg_left_cs.fasta'
                tnr = f'{filename}train_neg_right_cs.fasta'
                
                # Get sequence numbers
                tpl_num = get_sequences_num(tpl)
                tpr_num = get_sequences_num(tpr)
                tnl_num = get_sequences_num(tnl)
                tnr_num = get_sequences_num(tnr)
                
                # Check if tpl, tpr, tnl, tnr are not equal to i
                if tpl_num != i or tpr_num != i or tnl_num != i or tnr_num != i:
                    print(f'Task {task_num} mismatch. Expected: {i}, Found: tpl={tpl_num}, tpr={tpr_num}, tnl={tnl_num}, tnr={tnr_num}')
                    pad_sequence(task_num, i, j)
