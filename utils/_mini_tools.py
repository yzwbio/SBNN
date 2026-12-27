# -*- encoding: utf-8 -*-
# @Time     :   2023/03/11 15:23:57
# @Author   :   Yizheng Wang
# @E-mail   :   wyz020@126.com
# @Function :   保存一下常用的简单的IO代码片段，以供调用

import time
import numpy as np
import yaml
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import List
from tabulate import tabulate


def send_email(receiver, subject, message_body):
    """
    Sends an email notification after the completion of a deep learning experiment.

    Parameters:
        receiver (str): The email address of the recipient.
        subject (str): The subject of the email.
        message_body (str): The content/body of the email.
    """
    # Create the email message
    msg = MIMEMultipart()
    msg['From'] = 'uestc_malab@163.com'
    msg['To'] = receiver
    msg['Subject'] = subject

    # Attach the body content to the email
    msg.attach(MIMEText(message_body, 'plain'))

    # Set up the SMTP server and send the email
    try:
        server = smtplib.SMTP_SSL('smtp.163.com', 465)  # Connect to the SMTP server
        server.login('uestc_malab@163.com', 'BLQQIYVGTSZABXTU')  # Log in with your email credentials
        server.sendmail('uestc_malab@163.com', receiver, msg.as_string())  # Send the email
        print(f"Email sent successfully to {receiver}")
    except Exception as e:
        print(f"Failed to send email. Error: {e}")
    finally:
        server.quit()  # Ensure the server connection is closed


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