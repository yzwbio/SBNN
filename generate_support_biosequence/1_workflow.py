# -*- encoding: utf-8 -*-
# @Time     :  2024/03/25 19:39:44
# @Author   :  Yizheng Wang
# @E-mail   :  wyz020@126.com
# @Function :  None

from _0_split_sequences import split_sequences
from _1_generate_consensus_sequences import generate_consensus_sequences
from _3_calculate_consensus_weight import calculate_consensus_weight
from _4_calculate_features import calculate_features
# from _5_tar_dir import tar_dir

if __name__ == "__main__":
    
    #-------- Hyperparameter Setting Area--------#
    task_num_list = list(range(9101, 9119)) + list(range(9201, 9219)) + list(range(9301, 9319)) + list(range(9401, 9419))
    consensus_sequences_num=100
    frequency=0.1
    #--------------------------------------------#

    for task_num in task_num_list:
        split_sequences(task_num)
        generate_consensus_sequences(task_num, consensus_sequences_num, frequency)
        calculate_consensus_weight(task_num, consensus_sequences_num, frequency)
        calculate_features(task_num, consensus_sequences_num, frequency)
    # tar_dir(task_num)
