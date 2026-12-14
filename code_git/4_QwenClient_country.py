# -*- coding: utf-8 -*-
"""
Created on Mon Jan 19 15:20:34 2026

@author: 57806
"""

import pandas as pd
import requests
import json
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
from retry import retry
import threading
from tqdm import tqdm
import time


class QwenClient:
    """Qwen客户端类，封装API调用和线程安全控制"""
    
    def __init__(self, api_key, base_url, model="qwen-plus", max_workers=5):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.semaphore = threading.Semaphore(max_workers)  # 控制并发数
        self.lock = threading.Lock()  # 用于线程安全打印
    
    @retry(tries=3, delay=1, backoff=2)
    def query_country(self, organization_name):
        """查询组织对应的国家信息"""
        prompt = f"请直接返回这个组织对应的国家名称（英文），如China，United States，不要任何解释：{organization_name}"
        messages = [
            {
                "role": "system", 
                "content": "你是一个信息检索助手。"
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
        
        with self.semaphore:  # 控制并发
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.1,
                    timeout=300
                )
                
                country = response.choices[0].message.content
                country = country.strip().replace('"', '').replace("'", "").split('\n')[0]
                
                # 线程安全打印
                with self.lock:
                    print(f"成功为 '{organization_name}' 推断国家: {country}")
                
                return country if country and len(country) < 50 else None
                
            except Exception as e:
                with self.lock:
                    print(f"处理 '{organization_name}' 时出错: {str(e)}")
                return None


def get_country_by_organization_multithread(df, organization_col='organization', 
                                          country_col='organization_country', 
                                          max_workers=5, api_key=None, base_url=None):
    """
    通过多线程方式调用Qwen模型为DataFrame中的organization推断对应的organization_country
    
    参数:
        df (pd.DataFrame): 包含organization和organization_country列的DataFrame
        organization_col (str): organization列名，默认为'organization'
        country_col (str): organization_country列名，默认为'organization_country'
        max_workers (int): 最大线程数，默认为5
        api_key (str): API密钥
        base_url (str): API基础URL
    
    返回:
        pd.DataFrame: 更新后的DataFrame，包含推断的国家信息
    """
    # 复制原始DataFrame避免修改原数据
    result_df = df.copy()
    
    # 如果国家列不存在，创建新列
    if country_col not in result_df.columns:
        result_df[country_col] = None
    
    # 初始化Qwen客户端
    qwen_client = QwenClient(
        api_key=api_key or "sk-51f12b12f28d44ef8a95cc6d30ebbea3",
        base_url=base_url or "https://dashscope.aliyuncs.com/compatible-mode/v1",
        max_workers=max_workers
    )
    
    # 找出需要处理的行
    rows_to_process = []
    for idx, row in result_df.iterrows():
        organization = row[organization_col]
        
        # 跳过空值或已有国家信息的行
        if pd.isna(organization) or (not pd.isna(row[country_col]) and row[country_col] != ''):
            continue
        
        rows_to_process.append((idx, organization))
    
    if not rows_to_process:
        print("没有需要处理的数据")
        return result_df
    
    print(f"开始处理 {len(rows_to_process)} 条数据，使用 {max_workers} 个线程...")
    
    # 使用多线程处理
    def process_single_row(args):
        idx, organization = args
        country = qwen_client.query_country(organization)
        return idx, country
    
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        future_to_idx = {
            executor.submit(process_single_row, (idx, org)): idx 
            for idx, org in rows_to_process
        }
        
        # 使用tqdm显示进度条
        completed = 0
        with tqdm(total=len(rows_to_process), desc="处理进度") as pbar:
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    idx, country = future.result()
                    if country:
                        result_df.at[idx, country_col] = country
                    completed += 1
                    pbar.update(1)
                except Exception as e:
                    print(f"处理索引 {idx} 时发生错误: {str(e)}")
                    completed += 1
                    pbar.update(1)
    
    end_time = time.time()
    print(f"处理完成！总共处理 {len(rows_to_process)} 条数据，耗时 {end_time - start_time:.2f} 秒")
    
    return result_df


def get_country_by_organization(df, organization_col='organization', country_col='organization_country',
                              multithread=True, max_workers=5, api_key=None, base_url=None):
    """
    通过Qwen模型为DataFrame中的organization推断对应的organization_country
    支持单线程和多线程两种模式
    
    参数:
        df (pd.DataFrame): 包含organization和organization_country列的DataFrame
        organization_col (str): organization列名，默认为'organization'
        country_col (str): organization_country列名，默认为'organization_country'
        multithread (bool): 是否使用多线程，默认为True
        max_workers (int): 最大线程数，默认为5
        api_key (str): API密钥
        base_url (str): API基础URL
    
    返回:
        pd.DataFrame: 更新后的DataFrame，包含推断的国家信息
    """
    if multithread:
        return get_country_by_organization_multithread(
            df, organization_col, country_col, max_workers, api_key, base_url
        )
    else:
        # 单线程版本（原始逻辑）
        result_df = df.copy()
        
        if country_col not in result_df.columns:
            result_df[country_col] = None
        
        qwen_client = QwenClient(
            api_key=api_key or "sk-51f12b12f28d44ef8a95cc6d30ebbea3",
            base_url=base_url or "https://dashscope.aliyuncs.com/compatible-mode/v1",
            max_workers=1
        )
        
        for idx, row in result_df.iterrows():
            organization = row[organization_col]
            
            if pd.isna(organization) or (not pd.isna(row[country_col]) and row[country_col] != ''):
                continue
            
            country = qwen_client.query_country(organization)
            if country:
                result_df.at[idx, country_col] = country
        
        return result_df


# 使用示例
if __name__ == "__main__":
    # 读取数据
    df = pd.read_excel("C:/Users/57806/Desktop/机构所属国家-数据.xlsx")
    
    print("原始数据:")
    print(df)
    
    # 多线程调用（推荐）
    print("使用多线程处理...")
    updated_df = get_country_by_organization(
        df, 
        multithread=True, 
        max_workers=5,  # 根据API限制调整线程数
        api_key="sk-51f12b12f28d44ef8a95cc6d30ebbea3",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    
    print("\n更新后的数据:")
    print(updated_df)
    
    # 保存结果
    output_path = "C:/Users/57806/Desktop/机构所属国家-数据-多线程处理结果.xlsx"
    updated_df.to_excel(output_path, index=False)
    print(f"\n结果已保存到: {output_path}")