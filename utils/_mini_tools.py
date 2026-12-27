# -*- encoding: utf-8 -*-
# @Time     :   2023/03/11 15:23:57
# @Author   :   Yizheng Wang
# @E-mail   :   wyz020@126.com

import time
import numpy as np
import yaml
from pathlib import Path
from typing import List
from tabulate import tabulate


def save_list_to_txt(file_path, my_list):
    with open(file_path, "w") as f:
        for row in my_list:
            for col in row:
                f.write(str(col) + " ")
            f.write("\n")


def read_fasta(file_path):
    with open(file_path, 'r') as f:
        lines = f.readlines()
        even_lines = [line.strip() for line in lines[1::2]]
        return even_lines


def read_txt(file_path):
    with open(file_path, 'r') as f:
        lines = f.readlines()
        matrix = [[float(num) for num in line.split()] for line in lines]
    return matrix


def read_label_txt(file_path):
    with open(file_path, 'r') as file:
        content_list = [int(line.strip()) for line in file.readlines()]
    return content_list


def read_yaml(file_path):
    with open(file_path, 'r') as file:
        content = yaml.safe_load(file)
    return content

def convert_npy_to_txt(file_path, output_file_path=None):
    my_array = np.load(file_path)
    my_list = my_array.tolist()
    if output_file_path is not None:
        save_list_to_txt(output_file_path, my_list)
    else:
        txt_file_path = file_path.replace('.npy', '.txt')
        save_list_to_txt(txt_file_path, my_list)

def save_list_to_markdown(
    data: List[List],
    header_row: List[str],
    haeder_col: List[str],
    filepath: str,
    tablefmt: str = "github",
    floatfmt: str = ".5f"
):
    
    full_data = [[haeder_col[i]] + list(data[i]) for i in range(len(data))]

    table_str = tabulate(full_data, headers=header_row, tablefmt=tablefmt, floatfmt=floatfmt)

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(table_str)


def timer(func):
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        print(f"函数{func.__name__}()的运行时间为：{end_time - start_time:.4f} 秒")
        return result
    return wrapper


if __name__ == "__main__":

    pass
