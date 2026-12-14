# -*- coding: utf-8 -*-
"""
Created on Tue Jan 20 08:30:26 2026

@author: 57806
"""

import pandas as pd
import os
import glob
import re

def merge_excel_files_with_filename(folder_path, output_file='merged_data.xlsx'):
    """
    合并文件夹中所有Excel文件到一个DataFrame，并添加处理后的文件名列
    
    参数:
    folder_path: Excel文件所在的文件夹路径
    output_file: 合并后保存的文件名
    """
    # 获取所有Excel文件路径
    excel_files = glob.glob(os.path.join(folder_path, '*.xlsx')) + \
                  glob.glob(os.path.join(folder_path, '*.xls'))
    
    if not excel_files:
        print("未找到Excel文件")
        return None
    
    # 创建空列表存储所有DataFrame
    df_list = []
    
    for file_path in excel_files:
        try:
            # 读取Excel文件
            df = pd.read_excel(file_path)
            
            # 获取文件名（不含扩展名）
            file_name = os.path.splitext(os.path.basename(file_path))[0]
            
            # 在字母和数字之间添加冒号
            processed_name = re.sub(r'([a-zA-Z]+)(\d+)', r'\1:\2', file_name)
            # 处理数字在前字母在后的情况
            processed_name = re.sub(r'(\d+)([a-zA-Z]+)', r'\1:\2', processed_name)
            
            # 添加文件名列
            df['文件名称'] = processed_name
            
            # 添加到列表
            df_list.append(df)
            print(f"已处理文件: {file_name} -> {processed_name}")
            
        except Exception as e:
            print(f"处理文件 {file_path} 时出错: {str(e)}")
            continue
    
    if not df_list:
        print("没有成功读取任何文件")
        return None
    
    # 合并所有DataFrame
    combined_df = pd.concat(df_list, ignore_index=True)
    
    # 保存合并后的文件
    combined_df.to_excel(output_file, index=False)
    print(f"合并完成！共处理 {len(df_list)} 个文件，保存为: {output_file}")
    
    return combined_df

# 使用示例
if __name__ == "__main__":
    # 指定包含Excel文件的文件夹路径
    folder_path = r'D:/research/2025/LLM赋能KG/文献数据/wos/wos_cite'  # 请修改为实际路径
    
    # 执行合并
    result_df = merge_excel_files_with_filename(folder_path)
    
    # 显示合并后的数据前几行
    if result_df is not None:
        print("\n合并后的数据形状:", result_df.shape)
        print(result_df.head())
    # 保存结果
    output_path = "D:/research/2025/LLM赋能KG/文献数据/wos/数据清洗/cited_all_data.xlsx"
    result_df.to_excel(output_path, index=False)
    