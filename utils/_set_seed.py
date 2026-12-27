# -*- encoding: utf-8 -*-
# @Time     :   2023/09/01 10:56:44
# @Author   :   Yizheng Wang
# @E-mail   :   wyz020@126.com
# @Function :   None

import numpy as np
import torch

def set_global_seed(seed=0):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

if __name__ == "__main__":
    pass