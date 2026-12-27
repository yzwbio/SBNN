# -*- encoding: utf-8 -*-
# @Time     :  2023/11/28 19:47:12
# @Author   :  Yizheng Wang
# @E-mail   :  wyz020@126.com
# @Function :  None

import os

# 压缩多个文件夹到一个压缩包中
def zip_dirs(base_dir, dir_names, output_filename):
    with open(output_filename, 'w') as output_file:
        os.system(f'tar -czvf {output_filename} -C {base_dir} ' + ' '.join(dir_names))

if __name__ == "__main__":
    
    #-------- Hyperparameter Setting Area--------#
    base_dir = "datasets"
    # dir_names = ["task1", "task2", "task3"]  # 需要压缩的多个文件夹名称
    dir_names = [9110, 9210, 9310, 9410, 9111, 9211, 9311, 9411, 9112, 9212, 9312, 9412, 9113, 9213, 9313, 9413, 9114, 9214, 9314, 9414, 9115, 9215, 9315, 9415, 9116, 9216, 9316, 9416, 9117, 9217, 9317, 9417, 9118, 9218, 9318, 9418]
    output_filename = "datasets/all_tasks.tar.gz"  # 输出的压缩文件名
    #--------------------------------------------#
    
    zip_dirs(base_dir, dir_names, output_filename)