# -*- encoding: utf-8 -*-
# @Time     :  2023/10/13 21:23:00
# @Author   :  Yizheng Wang
# @E-mail   :  wyz020@126.com
# @Function :  None

import os

def read_fasta(file_path):
    with open(file_path, 'r') as f:
        lines = f.readlines()
        even_lines = [line.strip() for line in lines[1::2]]
        return even_lines

def parse_fasta_for_pos_neg(file_path):
    with open(file_path, 'r') as f:
        lines = f.readlines()

        positive_count = 0
        negative_count = 0
        for line in lines:
            if line.startswith('>p'):
                positive_count += 1
            elif line.startswith('>n'):
                negative_count += 1

        sequences = [line.strip() for line in lines[1::2]]
        pos_sequences = sequences[:positive_count]
        neg_sequences = sequences[positive_count:]

        return pos_sequences, neg_sequences

def split_left_right(sequences):
    left_sequences = []
    right_sequences = []

    for seq in sequences:
        center = len(seq) // 2
        left_sequences.append(seq[:center])
        right_sequences.append(seq[center+1:])

    return left_sequences, right_sequences

def generate_label_file(positive_num, negative_num, output_file):
    with open(output_file, 'w') as file:
        for _ in range(positive_num):
            file.write("1\n")

        for _ in range(negative_num):
            file.write("0\n")

def save_sequences_as_fasta(sequences, save_filename, header_name):
    with open(save_filename, "w") as file:
        for i, seq in enumerate(sequences, 1):
            file.write(f">{header_name}{i}\n")
            file.write(f"{seq}\n")

def create_folder(folder_path):
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

def split_sequences(task_num):
    test_file_name = f"{task_num}/test.fasta"
    test_pos, test_neg = parse_fasta_for_pos_neg(test_file_name)
    generate_label_file(len(test_pos), len(test_neg), f"{task_num}/test_label.txt")
    test_all_samples = read_fasta(test_file_name)
    test_left, test_right = split_left_right(test_all_samples)
    create_folder(f"{task_num}/0_splited_sequences")
    save_sequences_as_fasta(test_left, f"{task_num}/0_splited_sequences/test_left.fasta", 'test_left')
    save_sequences_as_fasta(test_right, f"{task_num}/0_splited_sequences/test_right.fasta", 'test_right')

    train_file_name = f"{task_num}/train.fasta"
    train_pos, train_neg = parse_fasta_for_pos_neg(train_file_name)
    generate_label_file(len(train_pos), len(train_neg), f"{task_num}/train_label.txt")
    train_all_saples = read_fasta(train_file_name)
    train_left, train_right = split_left_right(train_all_saples)
    save_sequences_as_fasta(train_left, f"{task_num}/0_splited_sequences/train_left.fasta", 'train_left')
    save_sequences_as_fasta(train_right, f"{task_num}/0_splited_sequences/train_right.fasta", 'train_right')

    splited_sequences_folder_name = f"{task_num}/0_splited_sequences"
    create_folder(splited_sequences_folder_name)
    train_pos_left, train_pos_right = split_left_right(train_pos)
    train_neg_left, train_neg_right = split_left_right(train_neg)
    save_sequences_as_fasta(train_pos_left, f"{splited_sequences_folder_name}/train_pos_left.fasta", 'train_pos_left')
    save_sequences_as_fasta(train_pos_right, f"{splited_sequences_folder_name}/train_pos_right.fasta", 'train_pos_right')
    save_sequences_as_fasta(train_neg_left, f"{splited_sequences_folder_name}/train_neg_left.fasta", 'train_neg_left')
    save_sequences_as_fasta(train_neg_right, f"{splited_sequences_folder_name}/train_neg_right.fasta", 'train_neg_right')

if __name__ == "__main__":

    #-------- Hyperparameter Setting Area--------#
    task_num_list = list(range(9101, 9119)) + list(range(9201, 9219)) + list(range(9301, 9319)) + list(range(9401, 9419))

    #--------------------------------------------#
    for task_num in task_num_list:
        split_sequences(task_num)
