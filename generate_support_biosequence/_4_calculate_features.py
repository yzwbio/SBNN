# -*- encoding: utf-8 -*-
# @Time     :   2023/03/15 23:21:46
# @Author   :   Yizheng Wang
# @E-mail   :   wyz020@126.com
# @Function :   None

from Bio.Align import PairwiseAligner
from functools import partial
from multiprocessing import Pool
import numpy as np
import os

def get_max_length(nested_list):
    max_len3 = 0
    for sublist in nested_list:
        for subsublist in sublist:
            if len(subsublist) > max_len3:
                max_len3 = len(subsublist)
    return max_len3

def pad_to_length(lst, length, padding=0):
    if len(lst) > length:
        return lst[:length]  # 截断到指定长度
    return lst + [padding] * (length - len(lst))

def padding(nested_list, max_len3):
    for i in range(len(nested_list)):
        for j in range(len(nested_list[i])):
            nested_list[i][j] = pad_to_length(nested_list[i][j], max_len3)

    return nested_list


def create_folder(folder_path):
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)


def read_fasta(file_path):
    with open(file_path, 'r') as f:
        lines = f.readlines()
        even_lines = [line.strip() for line in lines[1::2]]
        return even_lines



def compute_smithwaterman_features(query, target_list):
    aligner = PairwiseAligner()
    aligner.mode = 'global'
    aligner.match_score = 1
    aligner.mismatch_score = -1
    aligner.open_gap_score = -2
    aligner.extend_gap_score = -1

    features_list = []
    for target in target_list:
        alignments = aligner.align(query, target)
        alignment = alignments[0]
        alignment_str = str(alignment).split('\n')[1]

        base_scores = []
        in_gap = None
        
        for char in alignment_str:
            if char == "|":
                base_scores.append(aligner.match_score)
                in_gap = None
            elif char == ".":
                base_scores.append(aligner.mismatch_score)
                in_gap = None
            elif char == "-":
                if in_gap is None:
                    base_scores.append(aligner.open_gap_score)
                    in_gap = True
                else:
                    base_scores.append(aligner.extend_gap_score)
                    
        features_list.append(base_scores)

    return features_list


def compute_smithwaterman_features_list(queries, targets, process_num):
    features_list_list = [[None]*len(targets) for _ in range(len(queries))]
    with Pool(processes=process_num) as pool:
        results = []
        for i, query in enumerate(queries):
            result = pool.apply_async(compute_smithwaterman_features, args=(query, targets))
            results.append((i, result))
        for i, result in results:
            similarities = result.get()
            for j, similarity in enumerate(similarities):
                features_list_list[i][j] = similarity
    return features_list_list

def calculate_features(task_num, consensus_sequences_num, frequency):

    cs_left_positive_list = read_fasta(f'{task_num}/1_consensus_sequences/num={consensus_sequences_num}_fre={frequency}/train_pos_left_cs.fasta')
    cs_left_negative_list = read_fasta(f'{task_num}/1_consensus_sequences/num={consensus_sequences_num}_fre={frequency}/train_neg_left_cs.fasta')
    cs_right_positive_list = read_fasta(f'{task_num}/1_consensus_sequences/num={consensus_sequences_num}_fre={frequency}/train_pos_right_cs.fasta')
    cs_right_negative_list = read_fasta(f'{task_num}/1_consensus_sequences/num={consensus_sequences_num}_fre={frequency}/train_neg_right_cs.fasta')

    cs_left_list = cs_left_positive_list + cs_left_negative_list
    cs_right_list = cs_right_positive_list + cs_right_negative_list

    train_sequences_left_list = read_fasta(f'{task_num}/0_splited_sequences/train_left.fasta')
    train_sequences_right_list = read_fasta(f'{task_num}/0_splited_sequences/train_right.fasta')
    test_sequences_left_list = read_fasta(f'{task_num}/0_splited_sequences/test_left.fasta')
    test_sequences_right_list = read_fasta(f'{task_num}/0_splited_sequences/test_right.fasta')

    train_left_feature_list = compute_smithwaterman_features_list(train_sequences_left_list, cs_left_list, 50)
    train_right_feature_list = compute_smithwaterman_features_list(train_sequences_right_list, cs_right_list, 50)
    test_left_feature_list = compute_smithwaterman_features_list(test_sequences_left_list, cs_left_list, 50)
    test_right_feature_list = compute_smithwaterman_features_list(test_sequences_right_list, cs_right_list, 50)

    train_left_max_len3 = get_max_length(train_left_feature_list)
    train_right_max_len3 = get_max_length(train_right_feature_list)
    padded_train_left_feature_list = np.array(padding(train_left_feature_list, train_left_max_len3))
    padded_train_right_feature_list = np.array(padding(train_right_feature_list, train_right_max_len3))
    padded_test_left_feature_list = np.array(padding(test_left_feature_list, train_left_max_len3))
    padded_test_right_feature_list = np.array(padding(test_right_feature_list, train_right_max_len3))

    create_folder(f'{task_num}/3_features')
    np.save(f'{task_num}/3_features/train_left_feature_num={consensus_sequences_num}_fre={frequency}.npy', padded_train_left_feature_list)
    np.save(f'{task_num}/3_features/train_right_feature_num={consensus_sequences_num}_fre={frequency}.npy', padded_train_right_feature_list)
    np.save(f'{task_num}/3_features/test_left_feature_num={consensus_sequences_num}_fre={frequency}.npy', padded_test_left_feature_list)
    np.save(f'{task_num}/3_features/test_right_feature_num={consensus_sequences_num}_fre={frequency}.npy', padded_test_right_feature_list)


if __name__ == "__main__":
    
    #-------- Hyperparameter Setting Area--------#
    task_num_list = list(range(9101, 9119)) + list(range(9201, 9219)) + list(range(9301, 9319)) + list(range(9401, 9419))
    #--------------------------------------------#
    for i in [100]:
        for j in [0.1]:
            for task_num in task_num_list:
                calculate_features(task_num, i, j)
