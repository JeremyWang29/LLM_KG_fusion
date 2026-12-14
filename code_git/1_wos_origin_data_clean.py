# -*- coding: utf-8 -*-
"""
Created on Tue Dec 23 14:30:49 2025

@author: 57806
"""

import os
import pandas as pd
import glob
from pandas.api.types import CategoricalDtype
import re
import json
from typing import List, Dict, Tuple
import requests

from difflib import SequenceMatcher

def merge_txt_files_to_dataframe(folder_path, delimiter='\t', encoding='utf-8', output_file=None):
    """
    遍历文件夹下的所有TXT文件，合并为一个DataFrame并保留所有字段
    
    参数:
    folder_path (str): 文件夹路径
    delimiter (str): TXT文件的分隔符，默认为制表符
    encoding (str): 文件编码，默认为utf-8
    output_file (str): 合并后保存的文件路径（可选）
    
    返回:
    pd.DataFrame: 合并后的DataFrame
    """
    # 方法1：使用glob获取所有txt文件路径 [1,4](@ref)
    txt_files = glob.glob(os.path.join(folder_path, "*.txt"))
    
    # 方法2：使用os.listdir（如果glob找不到文件，使用此方法）[2,3](@ref)
    if not txt_files:
        txt_files = [os.path.join(folder_path, f) for f in os.listdir(folder_path) 
                    if f.endswith('.txt')]
    
    if not txt_files:
        print("未找到TXT文件!")
        return None
    
    print(f"找到 {len(txt_files)} 个TXT文件")
    
    # 存储所有DataFrame的列表 [3](@ref)
    dataframes_list = []
    
    for file_path in txt_files:
        try:
            # 读取TXT文件 [1,5](@ref)
            df = pd.read_csv(file_path, delimiter=delimiter, encoding=encoding)
            
            # 添加来源文件标记 [2](@ref)
            df['source_file'] = os.path.basename(file_path)
            
            dataframes_list.append(df)
            print(f"成功读取: {os.path.basename(file_path)} (形状: {df.shape})")
            
        except Exception as e:
            print(f"读取文件 {os.path.basename(file_path)} 时出错: {e}")
            continue
    
    if not dataframes_list:
        print("没有成功读取任何TXT文件!")
        return None
    
    # 合并所有DataFrame [6,7,8](@ref)
    # 使用outer连接确保保留所有字段 [8](@ref)
    merged_df = pd.concat(dataframes_list, axis=0, ignore_index=True, join='outer')
    
    # 删除空列
    merged_df = merged_df.dropna(axis=1, how='all')
    
    merged_df["TI"] = merged_df["TI"].replace('[arXiv]', '')
    
    # 重复值处理
    """
    correct_order = ['corecollection.txt', 'cscd.txt', 'medline.txt', 'inspect1.txt', 'inspect2.txt', 'inspect3.txt', 'prequest.txt', 'preprint.txt']
    file_category = CategoricalDtype(categories=correct_order, ordered=True)
    merged_df['source_file'] = merged_df['source_file'].astype(file_category)
    merged_df = merged_df.sort_values('source_file')
    
    merged_df_no_duplicates = merged_df[merged_df['AB'].notna()].drop_duplicates(subset=['AB'], keep='first', ignore_index=True)
    df_final = pd.concat([merged_df_no_duplicates,merged_df[merged_df['AB'].isna()]])
    
    print(f"\n合并完成! 总行数: {len(df_final)}")
    print(f"总列数: {len(df_final.columns)}")
    print("列名:", list(df_final.columns))
    """


    
    return merged_df

def advanced_merge_with_validation(folder_path, specific_columns=None, **kwargs):
    """
    进阶版：带数据验证和列对齐的合并函数
    
    参数:
    folder_path (str): 文件夹路径
    specific_columns (list): 指定需要保留的列（可选）
    **kwargs: 其他参数传递给merge_txt_files_to_dataframe
    """
    # 基本合并
    merged_df = merge_txt_files_to_dataframe(folder_path, **kwargs)
    
    if merged_df is None:
        return None
    
    # 列处理
    if specific_columns:
        # 只保留指定的列
        available_columns = [col for col in specific_columns if col in merged_df.columns]
        missing_columns = [col for col in specific_columns if col not in merged_df.columns]
        
        if missing_columns:
            print(f"警告: 以下列不存在: {missing_columns}")
        
        merged_df = merged_df[available_columns]
    
    # 数据质量检查
    print("\n=== 数据质量报告 ===")
    print(f"总行数: {len(merged_df)}")
    print(f"总列数: {len(merged_df.columns)}")
    print(f"缺失值统计:")
    print(merged_df.isnull().sum())
    
    return merged_df


def prequest_c1_data(df):
    df.loc[df['source_file'] == 'prequest.txt', 'C1'] = "[" + (df.loc[df['source_file'] == 'prequest.txt', 'AU'] 
                                         + "]" +
                                         df.loc[df['source_file'] == 'prequest.txt', 'C1'])

    return df




def calculate_similarity(str1, str2):
    """计算两个字符串的相似度（0-1之间）"""
    return SequenceMatcher(None, str(str1), str(str2)).ratio()

def remove_duplicates_by_cross_similarity(df, col_a, col_b, threshold=0.85):
    """
    基于A列和B列的行间相似度标记重复行
    当两行在A列和B列的相似度都超过阈值时，视为重复行，用新列标记重复关系
    """
    # 数据预处理：处理NaN值并转换为字符串
    df_clean = df.copy()
    df_clean[col_a] = df_clean[col_a].astype(str).fillna('')
    df_clean[col_b] = df_clean[col_b].astype(str).fillna('')
    
    # 重置索引确保连续性
    df_clean = df_clean.reset_index(drop=True)
    
    # 确保有UT列，如果没有则创建基于索引的UT
    if 'UT' not in df_clean.columns:
        df_clean['UT'] = [f"UT_{i:06d}" for i in range(len(df_clean))]
    
    # 创建新列来标记重复关系
    df_clean['Original_UT'] = df_clean['UT']  # 初始化为自身的UT
    df_clean['Is_Duplicate'] = False  # 标记是否为重复行
    df_clean['Similarity_Group'] = -1  # 相似度组别标识
    
    # 记录已处理的组
    processed_groups = {}
    group_counter = 0
    total_rows = len(df_clean)
    
    print(f"开始处理 {total_rows} 行数据...")
    
    # 遍历每一行 - 使用iloc而不是at来避免索引问题
    for i in range(total_rows):
        if i % 100 == 0:  # 进度提示
            print(f"已处理 {i}/{total_rows} 行")
            
        current_row = df_clean.iloc[i]
        
        # 检查是否已经属于某个组
        if df_clean.iloc[i]['Similarity_Group'] != -1:
            continue
            
        # 创建新组
        group_counter += 1
        df_clean.loc[df_clean.index[i], 'Similarity_Group'] = group_counter
        processed_groups[group_counter] = {
            'indices': [i],
            'original_ut': df_clean.iloc[i]['UT']
        }
        
        # 与后续行比较 - 使用iloc避免索引问题
        for j in range(i + 1, total_rows):
            if df_clean.iloc[j]['Similarity_Group'] != -1:
                continue
                
            next_row = df_clean.iloc[j]
            
            # 计算A列和B列的相似度
            sim_a = calculate_similarity(current_row[col_a], next_row[col_a])
            sim_b = calculate_similarity(current_row[col_b], next_row[col_b])
            
            # 如果两列相似度都达到阈值，标记为重复
            if sim_a >= threshold and sim_b >= threshold:
                df_clean.loc[df_clean.index[j], 'Similarity_Group'] = group_counter
                df_clean.loc[df_clean.index[j], 'Original_UT'] = df_clean.iloc[i]['UT']
                df_clean.loc[df_clean.index[j], 'Is_Duplicate'] = True
                processed_groups[group_counter]['indices'].append(j)
                
                print(f"行 {j} 与行 {i} 相似 - A列: {sim_a:.2%}, B列: {sim_b:.2%}")
    
    # 统计结果
    duplicate_count = df_clean['Is_Duplicate'].sum()
    unique_groups = len(processed_groups)
    
    print(f"\n标记完成！")
    print(f"总行数: {total_rows}")
    print(f"唯一组数: {unique_groups}")
    print(f"标记为重复的行数: {duplicate_count}")
    print(f"保留的唯一行数: {total_rows - duplicate_count}")
    
    return df_clean

#处理大规模数据去重适用
def optimized_similarity_deduplication(df, col_a, col_b, threshold=0.85):
    """
    优化版本：使用向量化操作提高性能
    """
    df_clean = df.copy()
    df_clean[col_a] = df_clean[col_a].astype(str).fillna('')
    df_clean[col_b] = df_clean[col_b].astype(str).fillna('')
    
    # 为每行创建唯一标识
    identifiers = []
    for idx, row in df_clean.iterrows():
        identifiers.append(f"{row[col_a][:20]}_{row[col_b][:20]}")
    
    # 使用集合记录已出现的模式（简化比较）
    seen_patterns = set()
    keep_indices = []
    
    for i, ident in enumerate(identifiers):
        is_duplicate = False
        
        for pattern in seen_patterns:
            # 快速预筛选：如果标识符前缀不相似，跳过详细比较
            if ident.split('_')[0] not in pattern and pattern not in ident.split('_')[0]:
                continue
                
            # 详细相似度比较
            kept_idx = int(pattern.split('_')[-1])
            kept_row = df_clean.iloc[kept_idx]
            current_row = df_clean.iloc[i]
            
            sim_a = SequenceMatcher(None, current_row[col_a], kept_row[col_a]).ratio()
            sim_b = SequenceMatcher(None, current_row[col_b], kept_row[col_b]).ratio()
            
            if sim_a >= threshold and sim_b >= threshold:
                is_duplicate = True
                break
        
        if not is_duplicate:
            keep_indices.append(i)
            seen_patterns.add(f"{identifiers[i]}_{i}")
    
    return df.iloc[keep_indices].reset_index(drop=True)


# 使用示例
if __name__ == "__main__":
    # 基本用法
    folder_path = "D:/research/2025/LLM赋能KG/文献数据/wos/wos_origin"  # 替换为您的文件夹路径
    # output_file="D:/research/2025/LLM赋能KG/文献数据/wos/wos_origin.txt" 
    merged_df = merge_txt_files_to_dataframe(folder_path)
    # 处理prequest.txt文件中C1为空的数据
    merged_df = prequest_c1_data(merged_df)
    
    # remove_duplicates_by_cross_similarity更精准
    df_cleaned = remove_duplicates_by_cross_similarity(merged_df,'TI','AB', threshold=0.85)
    df_cleaned.to_csv("D:/research/2025/LLM赋能KG/文献数据/wos/wos_origin_b_re.txt" , sep='\t', index=False, encoding='utf-8')

    # optimized_similarity_deduplication速度更快，但会遗漏一部分
    # df_cleaned_op = optimized_similarity_deduplication(merged_df,'TI','AB', threshold=0.85)
    # df_cleaned_op.to_csv("D:/research/2025/LLM赋能KG/文献数据/wos/wos_origin_b.txt",  sep='\t', index=False, encoding='utf-8')
    # 保存结果（可选）[2](@ref)
    """
    if output_file:
        if output_file.endswith('.xlsx'):
            merged_df.to_excel(output_file, index=False)
        else:
            merged_df.to_csv(output_file, sep='\t', index=False, encoding='utf-8'
        print(f"结果已保存至: {output_file}")
    """ 