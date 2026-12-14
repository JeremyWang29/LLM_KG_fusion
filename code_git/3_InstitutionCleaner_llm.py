# -*- coding: utf-8 -*-
"""
Created on Thu May  7 15:11:25 2026

@author: 57806
"""

import re
import pandas as pd
from typing import Dict, List, Optional, Tuple
from openai import OpenAI
import time
import json
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

def query_qwen_for_full_name(org_name_with_abbr: str, abbreviation: str, api_key: str = "", base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1") -> Optional[str]:
    """
    调用Qwen API进行机构全称检索
    """
    if not api_key:
        print(f"Warning: No API key provided for Qwen. Skipping full name expansion for '{org_name_with_abbr}'")
        return None
    
    client = OpenAI(api_key=api_key, base_url=base_url)
    model = "qwen3-max"
    
    # 优化提示词，专注于获取机构的全称
    prompt = f"""请提供机构'{org_name_with_abbr}'的官方全称，这个名称中包含缩写'{abbreviation}'。
请只返回机构的全称，不要添加任何解释、说明或额外文字。

例如：
输入: "HEC Montreal"
输出: "École des hautes études commerciales de Montréal"

输入: "BMW Group"
输出: "Bayerische Motoren Werke Group"

输入: "General AI Research Institute"
输出: "General Artificial Intelligence Research Institute"

请提供'{org_name_with_abbr}'的全称："""
    
    messages = [
        {
            "role": "system", 
            "content": "你是一个专门提供机构全称信息的助手。只返回机构的全称，不要添加任何解释、说明或额外文字。如果不知道确切的全称，请返回原始名称。"
        },
        {
            "role": "user",
            "content": prompt
        }
    ]
    
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.1,
            max_tokens=100,
            timeout=30
        )
        
        result = response.choices[0].message.content.strip()
        # 清理结果，移除可能的引用标记
        result = re.sub(r'^["\']|["\']$', '', result)
        
        return result
        
    except Exception as e:
        print(f"Error querying Qwen for '{org_name_with_abbr}': {e}")
        return None

def extract_uppercase_abbreviations(text: str) -> List[str]:
    """
    从文本中提取全大写缩写
    
    Args:
        text: 文本
    
    Returns:
        提取到的全大写缩写列表
    """
    if not text or pd.isna(text) or str(text).lower() == 'nan' or str(text).strip() == '':
        return []
    
    text_str = str(text).strip()
    
    # 常见不需要处理的单词
    common_exceptions = {'AND', 'THE', 'FOR', 'OF', 'IN', 'ON', 'AT', 'TO', 'BY', 'WITH', 'FROM', 'USA', 'UK', 'US', 'EU'}
    
    abbreviations = []
    
    # 查找2-5个大写字母的缩写（包含数字）
    pattern = r'\b([A-Z]{2,5})\b'
    matches = re.findall(pattern, text_str)
    
    for match in matches:
        # 过滤常见单词
        if match in common_exceptions:
            continue
        
        # 如果是纯数字，跳过
        if match.isdigit():
            continue
        
        # 检查是否可能是普通单词（如果全大写但都是元音，可能不是缩写）
        vowels = set('AEIOU')
        consonant_count = sum(1 for char in match if char not in vowels)
        if consonant_count < 2 and len(match) > 2:
            # 但像"AI"这样的缩写是有效的
            if match not in ['AI', 'IT', 'AI']:
                continue
        
        # 检查是否是常见的学术领域缩写
        academic_abbrs = {'CS', 'EE', 'CE', 'ME', 'AE', 'BME', 'CHE', 'IE', 'MSE'}
        if match in academic_abbrs:
            continue  # 这些可能是专业领域，不是机构缩写
        
        abbreviations.append(match)
    
    return abbreviations

def process_excel_file(file_path: str, sheet_name: str, column_name: str, api_key: str = "", 
                      use_qwen: bool = True, output_path: str = None) -> pd.DataFrame:
    """
    处理Excel文件，查找含有全大写缩写的单元格并获取全称
    
    Args:
        file_path: Excel文件路径
        sheet_name: 工作表名称
        column_name: 要处理的列名
        api_key: Qwen API密钥
        use_qwen: 是否使用Qwen API
        output_path: 输出文件路径
    
    Returns:
        处理后的DataFrame
    """
    # 读取Excel文件
    print(f"读取文件: {file_path}")
    df = pd.read_excel(file_path, sheet_name=sheet_name)
    
    if column_name not in df.columns:
        raise ValueError(f"列 '{column_name}' 不在数据框中")
    
    # 创建新列存储全称
    full_name_column = f"{column_name}_full"
    abbreviation_column = f"{column_name}_abbr"
    df[full_name_column] = df[column_name]
    df[abbreviation_column] = ""
    
    # 统计信息
    total_rows = len(df)
    rows_with_abbr = 0
    rows_processed = 0
    
    print(f"总行数: {total_rows}")
    print("开始处理...")
    
    # 手动映射已知缩写
    manual_mapping = {
        "HEC": "École des Hautes Études Commerciales",
        "HEC MONTREAL": "École des Hautes Études Commerciales de Montréal",
        "BMW": "Bayerische Motoren Werke",
        "AI": "Artificial Intelligence",
        "MIT": "Massachusetts Institute of Technology",
        "IBM": "International Business Machines",
        "UNESCO": "United Nations Educational, Scientific and Cultural Organization",
        "IEEE": "Institute of Electrical and Electronics Engineers",
        "ACM": "Association for Computing Machinery",
        "NASA": "National Aeronautics and Space Administration",
        "WHO": "World Health Organization"
    }
    
    # 创建进度条
    for idx, row in tqdm(df.iterrows(), total=total_rows, desc="处理进度"):
        original_name = row[column_name]
        
        # 跳过空值
        if pd.isna(original_name) or str(original_name).strip() == '':
            df.at[idx, abbreviation_column] = "无"
            continue
        
        original_name_str = str(original_name).strip()
        
        # 提取缩写
        abbreviations = extract_uppercase_abbreviations(original_name_str)
        
        if abbreviations:
            rows_with_abbr += 1
            abbr_str = ", ".join(abbreviations)
            df.at[idx, abbreviation_column] = abbr_str
            
            # 如果有缩写，尝试获取全称
            if use_qwen and api_key:
                # 使用第一个缩写作为主要缩写
                main_abbr = abbreviations[0]
                
                # 检查手动映射
                manual_full_name = None
                for abbr, full in manual_mapping.items():
                    if abbr in original_name_str.upper():
                        # 简单替换
                        manual_full_name = original_name_str.replace(abbr, full)
                        break
                
                if manual_full_name and manual_full_name != original_name_str:
                    # 使用手动映射结果
                    df.at[idx, full_name_column] = manual_full_name
                    print(f"[手动映射] '{original_name_str}' -> '{manual_full_name}'")
                else:
                    # 调用Qwen API
                    full_name = query_qwen_for_full_name(original_name_str, main_abbr, api_key)
                    
                    if full_name and full_name != original_name_str and full_name != "Unknown":
                        df.at[idx, full_name_column] = full_name
                        print(f"[Qwen API] '{original_name_str}' -> '{full_name}'")
                    else:
                        # 保持原样
                        print(f"[保持原样] '{original_name_str}' (未找到更好的全称)")
                    
                    # 避免请求过于频繁
                    time.sleep(0.5)
            else:
                # 不使用Qwen，尝试手动映射
                full_name = original_name_str
                for abbr, full in manual_mapping.items():
                    if abbr in original_name_str.upper():
                        # 替换缩写
                        full_name = full_name.replace(abbr, full)
                        full_name = full_name.replace(abbr.title(), full)  # 处理首字母大写
                        full_name = full_name.replace(abbr.lower(), full.lower())  # 处理小写
                
                if full_name != original_name_str:
                    df.at[idx, full_name_column] = full_name
                    print(f"[手动处理] '{original_name_str}' -> '{full_name}'")
        else:
            df.at[idx, abbreviation_column] = "无"
        
        rows_processed += 1
        
        # 每处理100行输出一次统计
        if rows_processed % 100 == 0:
            print(f"已处理: {rows_processed}/{total_rows}, 发现缩写: {rows_with_abbr}")
    
    # 输出统计信息
    print(f"\n处理完成!")
    print(f"总行数: {total_rows}")
    print(f"发现缩写: {rows_with_abbr} 行 ({rows_with_abbr/total_rows*100:.1f}%)")
    
    # 保存到新文件
    if output_path:
        # 如果没有指定输出路径，在原始文件名后添加"_processed"
        if not output_path:
            import os
            base_name = os.path.splitext(file_path)[0]
            output_path = f"{base_name}_processed.xlsx"
        
        print(f"保存到: {output_path}")
        df.to_excel(output_path, index=False)
    
    return df

def process_dataframe(df: pd.DataFrame, column_name: str, api_key: str = "", 
                     use_qwen: bool = True) -> pd.DataFrame:
    """
    直接处理DataFrame
    
    Args:
        df: DataFrame
        column_name: 要处理的列名
        api_key: Qwen API密钥
        use_qwen: 是否使用Qwen API
    
    Returns:
        处理后的DataFrame
    """
    if column_name not in df.columns:
        raise ValueError(f"列 '{column_name}' 不在数据框中")
    
    # 创建新列存储全称
    full_name_column = f"{column_name}_full"
    abbreviation_column = f"{column_name}_abbr"
    df[full_name_column] = df[column_name]
    df[abbreviation_column] = ""
    
    # 手动映射已知缩写
    manual_mapping = {
    }
    
    for idx, row in df.iterrows():
        original_name = row[column_name]
        
        # 跳过空值
        if pd.isna(original_name) or str(original_name).strip() == '':
            df.at[idx, abbreviation_column] = "无"
            continue
        
        original_name_str = str(original_name).strip()
        
        # 提取缩写
        abbreviations = extract_uppercase_abbreviations(original_name_str)
        
        if abbreviations:
            abbr_str = ", ".join(abbreviations)
            df.at[idx, abbreviation_column] = abbr_str
            
            # 检查手动映射
            manual_full_name = None
            for abbr, full in manual_mapping.items():
                if abbr in original_name_str.upper():
                    # 简单替换
                    manual_full_name = original_name_str.replace(abbr, full)
                    break
            
            if manual_full_name and manual_full_name != original_name_str:
                # 使用手动映射结果
                df.at[idx, full_name_column] = manual_full_name
            elif use_qwen and api_key:
                # 调用Qwen API
                main_abbr = abbreviations[0]
                full_name = query_qwen_for_full_name(original_name_str, main_abbr, api_key)
                
                if full_name and full_name != original_name_str and full_name != "Unknown":
                    df.at[idx, full_name_column] = full_name
                
                # 避免请求过于频繁
                time.sleep(0.5)
        else:
            df.at[idx, abbreviation_column] = "无"
    
    return df

# 使用示例
if __name__ == "__main__":
    # Excel文件路径
    excel_path = "D:/research/2025/LLM赋能KG/文献数据/wos/数据清洗/all_authers_expanded_institutioncleaner_20260116_country_饼图_国家_机构update20261023.xlsx"
    sheet_name = "机构+国家清洗"
    column_name = "organization_清洗"
    
    # Qwen API密钥
    qwen_api_key = "sk-7260b7c099bb49039052d161d76d7ca5"  # 替换为你的API密钥
    
    try:
        # 处理Excel文件
        processed_df = process_excel_file(
            file_path=excel_path,
            sheet_name=sheet_name,
            column_name=column_name,
            api_key=qwen_api_key,
            use_qwen=True if qwen_api_key else False,
            output_path="D:/research/2025/LLM赋能KG/文献数据/wos/数据清洗/processed_abbreviations_20261030.xlsx"
        )
        
        # 显示处理结果示例
        print("\n处理结果示例:")
        sample_df = processed_df[[column_name, f"{column_name}_abbr", f"{column_name}_full"]].head(20)
        
        for idx, row in sample_df.iterrows():
            original = row[column_name]
            abbr = row[f"{column_name}_abbr"]
            full = row[f"{column_name}_full"]
            
            if abbr != "无" and original != full:
                print(f"原始: {original}")
                print(f"缩写: {abbr}")
                print(f"全称: {full}")
                print("-" * 50)
        
        # 统计信息
        total_rows = len(processed_df)
        rows_with_abbr = len(processed_df[processed_df[f"{column_name}_abbr"] != "无"])
        rows_modified = len(processed_df[processed_df[column_name] != processed_df[f"{column_name}_full"]])
        
        print(f"\n统计信息:")
        print(f"总行数: {total_rows}")
        print(f"含有缩写的行: {rows_with_abbr} ({rows_with_abbr/total_rows*100:.1f}%)")
        print(f"被修改的行: {rows_modified} ({rows_modified/total_rows*100:.1f}%)")
        
    except FileNotFoundError:
        print(f"文件未找到: {excel_path}")
        print("\n使用示例数据进行演示...")
"""      
        # 使用示例数据
        sample_data = {
            "organization_清洗": [
                "HEC Montreal",
                "BMW Group", 
                "General AI Research Institute",
                "MIT Press",
                "Stanford University",
                "IBM Research",
                "UNESCO Headquarters",
                "Harvard University",
                "MIT CSAIL",
                "Google AI"
            ]
        }
        
        sample_df = pd.DataFrame(sample_data)
        
        # 处理DataFrame
        processed_df = process_dataframe(
            df=sample_df,
            column_name="organization_清洗",
            api_key=qwen_api_key if qwen_api_key else "",
            use_qwen=True if qwen_api_key else False
        )
        
        print("处理结果:")
        for idx, row in processed_df.iterrows():
            original = row["organization_清洗"]
            abbr = row["organization_清洗_abbr"]
            full = row["organization_清洗_full"]
            
            print(f"原始: {original}")
            print(f"缩写: {abbr}")
            print(f"全称: {full}")
            print("-" * 50)
            """  