# -*- encoding: utf-8 -*-
# @Time     :  2024/09/24 20:00:33
# @Author   :  Yizheng Wang
# @E-mail   :  wyz020@126.com

import numpy as np
import re

def process_sequences(file_name, pos_num, neg_num):
    with open(file_name, 'r') as f:
        lines = f.readlines()

    # Each FASTA record occupies two lines, one header and one sequence.
    total_sequences = (pos_num + neg_num) * 2
    if len(lines) != total_sequences:
        print(f"Error: Total sequences do not match the provided pos and neg numbers in {file_name}")
        return

    pos_counter = 1
    neg_counter = 1
    new_lines = []

    # Positive records precede negative records. Number each class separately.
    for i in range(0, pos_num * 2, 2):
        header = f">p{pos_counter}\n"
        sequence = lines[i + 1]
        new_lines.append(header)
        new_lines.append(sequence)
        pos_counter += 1

    for i in range(pos_num * 2, total_sequences, 2):
        header = f">n{neg_counter}\n"
        sequence = lines[i + 1]
        new_lines.append(header)
        new_lines.append(sequence)
        neg_counter += 1

    with open(file_name, 'w') as f:
        f.writelines(new_lines)


def check_fasta_format(file_path):
    try:
        with open(file_path, 'r') as file:
            lines = file.read().strip().split('\n')
    except FileNotFoundError:
        print(f"Error: File {file_path} not found.")
        return False

    seq_pattern = re.compile(r'^[ATCGU]+$')
    p_count, n_count = 0, 0
    in_positive = True

    for i in range(0, len(lines), 2):
        if i+1 >= len(lines):
            print(f"{file_path} Error: Incomplete sequence data at line {i+1}.")
            return False

        header = lines[i].strip()
        sequence = lines[i+1].strip()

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
        
        if not seq_pattern.match(sequence):
            print(f"{file_path} Error: Sequence {sequence} contains invalid characters. Only A, T, C, G, U are allowed.")
            return False

    print(f"{file_path} format is valid.")
    return True


if __name__ == "__main__":
    
    task_num_list = list(range(9101, 9119)) + list(range(9201, 9219)) + list(range(9301, 9319)) + list(range(9401, 9419))
    train_pos_num = 500
    train_neg_num = train_pos_num
    test_pos_num = 250
    test_neg_num = test_pos_num


    for task_num in task_num_list:
        train_file_name = f'{task_num}/train.fasta'
        test_file_name = f'{task_num}/test.fasta'

        process_sequences(train_file_name, train_pos_num, train_pos_num)
        process_sequences(test_file_name, test_pos_num, test_neg_num)
