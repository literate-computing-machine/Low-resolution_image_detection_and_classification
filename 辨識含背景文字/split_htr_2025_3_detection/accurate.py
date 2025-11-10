import cv2
import numpy as np
from PIL import Image
import math
import os
import pandas as pd

def levenshtein_distance(ground_truth, htr_texts):
    m, n = len(ground_truth), len(htr_texts)

    dp = [[0]*(n+1) for _ in range(m+1)]
    
    for i in range(m+1):
        dp[i][0] = i
    for j in range(n+1):
        dp[0][j] = j
        
    for i in range(1, m+1):
        for j in range(1, n+1):
            if ground_truth[i-1] == htr_texts[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = 1 + min(
                    dp[i-1][j],    
                    dp[i][j-1],   
                    dp[i-1][j-1]   
                )
                
    return dp[m][n]

def compute_accurate(filename, accuracy_list):
    df = pd.read_excel(r'D:\Thesis\papper oblique.xlsx', engine="openpyxl")

    row = df.index[df['影像檔名'] == f'{filename}.jpg'].tolist()

    file = df.loc[row,"文字檔名"].values[0]

    with open(rf"D:\實驗室\稿紙切割(翊暘)\split_htr_2025\AES_true/{file}", "r", encoding="utf-8") as f:
        # ground_truth = f.read().strip()
        ground_truth = f.read()
        ground_truth = ''.join(ground_truth.split())

    if os.path.exists(rf"D:\實驗室\稿紙切割(翊暘)\split_htr_2025\AES_img_htr/{filename}.txt"):
        with open(rf"D:\實驗室\稿紙切割(翊暘)\split_htr_2025\AES_img_htr/{filename}.txt", "r", encoding="utf-8") as f:
            # model_output = f.read().strip()
            model_output = f.read()
            model_output = ''.join(model_output.split())

    ed = levenshtein_distance(ground_truth, model_output)
    accuracy = (len(ground_truth) - ed) / len(ground_truth)
    accuracy_list.append(round(accuracy*100, 2))

    print(f"-----{filename}.jpg-----")
    print("編輯距離:", ed)
    print("正確率:", round(accuracy*100, 2))
    print("總字數:",len(ground_truth))
    print("輸出字數:",len(model_output))
    print()

accuracy_list = []
for image_path in os.listdir(r'D:\實驗室\稿紙切割(翊暘)\split_htr_2025\AES_img_htr'):
    compute_accurate(os.path.splitext(image_path)[0], accuracy_list)

print("平均準確率:", sum(accuracy_list)/len(accuracy_list))