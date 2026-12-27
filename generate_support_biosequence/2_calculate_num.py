# -*- encoding: utf-8 -*-
# @Time     :  2024/09/28 21:32:43
# @Author   :  Yizheng Wang
# @E-mail   :  wyz020@126.com

import numpy as np

def count_sequences(fasta_filename):
    positive_count = 0
    negative_count = 0

    try:
        with open(fasta_filename, 'r') as file:
            lines = file.readlines()
            
            for line in lines:
                line = line.strip()
                
                if line.startswith('>p'):
                    positive_count += 1
                elif line.startswith('>n'):
                    negative_count += 1
                    
        return positive_count, negative_count

    except FileNotFoundError:
        print(f"Error: File {fasta_filename} not found.")
        return None


if __name__ == "__main__":
    task_num_list = list(range(9101, 9119)) + list(range(9201, 9219)) + list(range(9301, 9319)) + list(range(9401, 9419))
    for task_num in task_num_list:
        train_fasta_filename = f"{task_num}/train.fasta"
        test_fasta_filename = f"{task_num}/test.fasta"
        train_positive, train_negative = count_sequences(train_fasta_filename)
        test_positive, test_negative = count_sequences(test_fasta_filename)
        print(f'| {task_num} | {train_positive} | {train_negative} | {test_positive} | {test_negative} |')
