# -*- encoding: utf-8 -*-
# @Time     :  2024/09/24 20:00:33
# @Author   :  Yizheng Wang
# @E-mail   :  wyz020@126.com
# @Function :  给fasta文件中p和n后面没有编号的序列注释行添加编号

import numpy as np
import re

def process_sequences(file_name, pos_num, neg_num):
    with open(file_name, 'r') as f:
        lines = f.readlines()

    # 确保序列的总数与输入的正负例数量相等
    total_sequences = (pos_num + neg_num) * 2  # 两倍因为每条序列有注释行和序列行
    if len(lines) != total_sequences:
        print(f"Error: Total sequences do not match the provided pos and neg numbers in {file_name}")
        return

    pos_counter = 1
    neg_counter = 1
    new_lines = []

    # 处理正例序列
    for i in range(0, pos_num * 2, 2):
        header = f">p{pos_counter}\n"
        sequence = lines[i + 1]  # 获取序列行
        new_lines.append(header)
        new_lines.append(sequence)
        pos_counter += 1

    # 处理负例序列
    for i in range(pos_num * 2, total_sequences, 2):
        header = f">n{neg_counter}\n"
        sequence = lines[i + 1]  # 获取序列行
        new_lines.append(header)
        new_lines.append(sequence)
        neg_counter += 1

    # 将新的内容写回文件
    with open(file_name, 'w') as f:
        f.writelines(new_lines)


def check_fasta_format(file_path):
    try:
        with open(file_path, 'r') as file:
            lines = file.read().strip().split('\n')
    except FileNotFoundError:
        print(f"Error: File {file_path} not found.")
        return False

    seq_pattern = re.compile(r'^[ATCGU]+$')  # 仅允许ATCGU的序列
    p_count, n_count = 0, 0
    in_positive = True  # 标志是否还在检查正例 

    for i in range(0, len(lines), 2):
        if i+1 >= len(lines):
            print(f"{file_path} Error: Incomplete sequence data at line {i+1}.")
            return False

        header = lines[i].strip()
        sequence = lines[i+1].strip()

        # 检查注释行
        if header.startswith('>p'):
            p_count += 1
            if not header == f'>p{p_count}':
                print(f"{file_path} Error: Header {header} is not in correct order. Expected >p{p_count}.")
                return False
            if not in_positive:
                print(f"{file_path} Error: Positive sequences (>p) found after negative sequences (>n).")
                return False
        elif header.startswith('>n'):
            n_count += 1
            if not header == f'>n{n_count}':
                print(f"{file_path} Error: Header {header} is not in correct order. Expected >n{n_count}.")
                return False
            in_positive = False
        else:
            print(f"{file_path} Error: Header {header} does not start with >p or >n.")
            return False
        
        # 检查序列行
        if not seq_pattern.match(sequence):
            print(f"{file_path} Error: Sequence {sequence} contains invalid characters. Only A, T, C, G, U are allowed.")
            return False

    print(f"{file_path} format is valid.")
    return True


if __name__ == "__main__":
    
    #-------- Hyperparameter Setting Area--------#
    task_num_list = list(range(9101, 9119)) + list(range(9201, 9219)) + list(range(9301, 9319)) + list(range(9401, 9419))
    train_pos_num = 500
    train_neg_num = train_pos_num
    test_pos_num = 250
    test_neg_num = test_pos_num
    #--------------------------------------------#


    for task_num in task_num_list:
        # 让用户输入文件名
        train_file_name = f'{task_num}/train.fasta'
        test_file_name = f'{task_num}/test.fasta'

        # 调用处理函数
        process_sequences(train_file_name, train_pos_num, train_pos_num)
        process_sequences(test_file_name, test_pos_num, test_neg_num)

        # 调用检查函数
        # check_fasta_format(train_file_name)
        # check_fasta_format(test_file_name)