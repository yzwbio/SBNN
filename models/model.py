# -*- encoding: utf-8 -*-
# @Time     :   2023/08/31 22:11:10
# @Author   :   Yizheng Wang
# @E-mail   :   wyz020@126.com
# @Function :   None

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader, TensorDataset, random_split
from torch.nn import TransformerEncoder, TransformerEncoderLayer
import math


def get_sinusoidal_positional_encoding(max_seq_len, d_model):
    pe = torch.zeros(max_seq_len, d_model)
    position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class CustomAttention(nn.Module):
    def __init__(self, d_model, nhead, prior_vector, batch_first=False):
        super(CustomAttention, self).__init__()
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, batch_first=batch_first)
        self.register_buffer("prior_vector", prior_vector.detach().reshape(1, -1), persistent=False)
        self.batch_first = batch_first

    def forward(self, query, key, value):
        bias = self.prior_vector.to(query).expand(query.size(1 if self.batch_first else 0), -1)
        attention_output, _ = self.multihead_attn(query, key, value, attn_mask=bias, need_weights=False)
        return attention_output


class CustomTransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout, prior_vector):
        super(CustomTransformerEncoderLayer, self).__init__()
        self.self_attn = CustomAttention(d_model, nhead, prior_vector, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src, src_mask=None, is_causal=None, src_key_padding_mask=None):
        # 注意力层
        src2 = self.self_attn(src, src, src)
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        # 前馈层
        src2 = self.linear2(self.dropout(F.relu(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src



class TransformerNewAttention(nn.Module):
    def __init__(self, left_consensus_weight, right_consensus_weight, sam_left_len, sam_right_len, sam_cs_num, fc_output_dim, 
                 encoder_nhead, encoder_feedforward_dim, encoder_layers_num, 
                 cls_hidden_dim, dropout_rate, class_num):
        super(TransformerNewAttention, self).__init__()
 
        #------------ 定义超参数 ------------#
        self.sam_left_len = sam_left_len
        self.sam_right_len = sam_right_len
        self.sam_cs_num = sam_cs_num
        self.fc_output_dim = fc_output_dim
        self.encoder_nhead = encoder_nhead
        self.encoder_feedforward_dim = encoder_feedforward_dim
        self.encoder_layers_num = encoder_layers_num
        self.cls_hidden_dim = cls_hidden_dim
        self.dropout_rate = dropout_rate
        self.class_num = class_num
        self.left_consensus_weight = left_consensus_weight
        self.right_consensus_weight = right_consensus_weight
        
        
        #------------ left和right的全连接层 ------------#
        self.fc_left_layers = nn.ModuleList([nn.Linear(self.sam_left_len, self.fc_output_dim, bias=False) for _ in range(self.sam_cs_num)])
        self.bn_left = nn.BatchNorm1d(self.fc_output_dim)
        self.relu_left = nn.ReLU()
        self.dropout_left = nn.Dropout(self.dropout_rate)

        self.fc_right_layers = nn.ModuleList([nn.Linear(self.sam_right_len, self.fc_output_dim, bias=False) for _ in range(self.sam_cs_num)])
        self.bn_right = nn.BatchNorm1d(self.fc_output_dim)
        self.relu_right = nn.ReLU()
        self.dropout_right = nn.Dropout(self.dropout_rate)
        
        #------------ left和right的Encoder层 ------------#
        # left_encoder_layer = TransformerEncoderLayer(d_model=self.fc_output_dim, nhead=self.encoder_nhead, dim_feedforward=self.encoder_feedforward_dim, dropout=self.dropout_rate)
        # right_encoder_layer = TransformerEncoderLayer(d_model=self.fc_output_dim, nhead=self.encoder_nhead, dim_feedforward=self.encoder_feedforward_dim, dropout=self.dropout_rate)

        left_custom_encoder_layer = CustomTransformerEncoderLayer(
            d_model=self.fc_output_dim, 
            nhead=self.encoder_nhead, 
            dim_feedforward=self.encoder_feedforward_dim, 
            dropout=self.dropout_rate,
            prior_vector=self.left_consensus_weight
        )

        right_custom_encoder_layer = CustomTransformerEncoderLayer(
            d_model=self.fc_output_dim, 
            nhead=self.encoder_nhead, 
            dim_feedforward=self.encoder_feedforward_dim, 
            dropout=self.dropout_rate,
            prior_vector=self.right_consensus_weight
        )


        self.left_transformer_encoder = TransformerEncoder(encoder_layer=left_custom_encoder_layer, num_layers=self.encoder_layers_num)
        self.right_transformer_encoder = TransformerEncoder(encoder_layer=right_custom_encoder_layer, num_layers=self.encoder_layers_num)

        self.left_positional_encoding = get_sinusoidal_positional_encoding(self.sam_cs_num, self.fc_output_dim)
        self.right_positional_encoding = get_sinusoidal_positional_encoding(self.sam_cs_num, self.fc_output_dim)

        #------------ 分类头 ------------#
        self.conv1 = nn.Conv2d(1, 4, kernel_size=(3, 3), stride=1, padding=1)
        self.conv2 = nn.Conv2d(4, 16, kernel_size=(3, 3), stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=(2, 2), stride=2)

        dummy_input = torch.randn(1, 1, sam_cs_num, 2 * fc_output_dim)  # 模拟输入，计算fc1的输入维度
        dummy_input = self.conv1(dummy_input)
        dummy_input = self.conv2(dummy_input)
        dummy_input = self.pool(dummy_input)
        dummy_input = dummy_input.view(dummy_input.size(0), -1)

        feature_size = dummy_input.size(1)
        self.fc1 = nn.Linear(feature_size, 512)
        self.fc2 = nn.Linear(512, self.class_num)


    def forward(self, x):
        batch_size = x.size(0)

        left_input, right_input = x.split([self.sam_left_len, self.sam_right_len], dim=1)

        left_outputs_tensor = torch.zeros(batch_size, self.fc_output_dim, self.sam_cs_num, device=x.device)
        for i in range(self.sam_cs_num):
            left_outputs_tensor[:, :, i] = self.dropout_left(self.relu_left(self.bn_left(self.fc_left_layers[i](left_input[:, :, i]))))

        right_outputs_tensor = torch.zeros(batch_size, self.fc_output_dim, self.sam_cs_num, device=x.device)
        for i in range(self.sam_cs_num):
            right_outputs_tensor[:, :, i] = self.dropout_right(self.relu_right(self.bn_right(self.fc_right_layers[i](right_input[:, :, i]))))

        left_outputs_tensor = left_outputs_tensor.permute(0, 2, 1)
        right_outputs_tensor = right_outputs_tensor.permute(0, 2, 1)

        left_positional_encoding = self.left_positional_encoding.to(x.device)
        right_positional_encoding = self.right_positional_encoding.to(x.device)

        # left_outputs_tensor += self.left_positional_encoding[:left_outputs_tensor.size(1), :].unsqueeze(0)
        # right_outputs_tensor += self.right_positional_encoding[:right_outputs_tensor.size(1), :].unsqueeze(0)
        left_outputs_tensor += left_positional_encoding[:left_outputs_tensor.size(1), :].unsqueeze(0)
        right_outputs_tensor += right_positional_encoding[:right_outputs_tensor.size(1), :].unsqueeze(0)
     
        # Transformer编码
        left_outputs_encoded = self.left_transformer_encoder(left_outputs_tensor)
        right_outputs_encoded = self.right_transformer_encoder(right_outputs_tensor)
        # print('left_outputs_encoded:', left_outputs_encoded.size())

        # 沿第三个维度拼接left和right的输出
        outputs_encoded = torch.cat((left_outputs_encoded, right_outputs_encoded), dim=2)

        # 添加通道数
        outputs_encoded = outputs_encoded.unsqueeze(1)

        # CNN分类
        x = self.conv1(outputs_encoded)
        x = self.conv2(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x
   


if __name__ == "__main__":

    pass