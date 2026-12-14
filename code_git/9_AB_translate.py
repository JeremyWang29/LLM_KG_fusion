# -*- coding: utf-8 -*-
"""
Created on Thu Jan 29 17:08:46 2026

@author: 57806
"""
import pandas as pd
import re
import numpy as np
from typing import Set, List, Dict, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import requests
import json
import threading
from openai import OpenAI
import pandas as pd
import spacy
import re
from typing import List, Set
import numpy as np
import os



class AB_translate:
    def __init__(self, api_key="sk-51f12b12f28d44ef8a95cc6d30ebbea3",base_url="https://dashscope.aliyuncs.com/compatible-mode/v1" , model="qwen-plus", max_workers=5):
        """
        初始化关键词清洗器
        
        参数:
        abbreviation_file_path: str, 缩写映射表Excel文件路径
        """
        self.concept_groups = {}
        self.abbreviation_map = {}
        self.semaphore = threading.Semaphore(max_workers)  # 控制并发数
        self.lock = threading.Lock()  # 用于线程安全打印
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.new_abbreviations = {}  # 存储新发现的缩写词映射
        
        
    def llm_translate(self, ab_text: str, min_keywords: int = 2, max_keywords: int = 10) -> Optional[str]:
        """
        从AB字段提取关键词（当DE为空时调用）
        
        参数:
        ab_text: str, AB字段的文本内容
        min_keywords: int, 最少提取关键词数量
        max_keywords: int, 最多提取关键词数量
        
        返回:
        Optional[str]: 提取的关键词字符串（分号分隔），失败返回None
        """
        if not ab_text or not isinstance(ab_text, str) or not ab_text.strip():
            return None
        
        # 构建提示词，要求提取2-10个关键词
        prompt = f"""
        请将下列英文翻译为中文。
        
        摘要：
        {ab_text[:3000]}  # 限制长度避免token超限
        """
        
        messages = [
            {
                "role": "system",
                "content": "你是一个知识图谱领域专业的翻译助手。只返回翻译内容，不要任何其他文本。"
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
        
        try:
            with self.semaphore:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.1,
                    max_tokens=500,
                    timeout=60
                )
            
            result = response.choices[0].message.content.strip()

           
            return result
            
        except Exception as e:
            print(f"从AB提取关键词失败: {e}")
            return None
    
    def preprocess_translate(self, df, ab_column='AB') -> pd.DataFrame:
        """
        预处理DE为空的情况，从AB提取关键词
        
        参数:
        df: pandas DataFrame
        de_column: str, DE列名
        ab_column: str, AB列名
        
        返回:
        pd.DataFrame: 预处理后的DataFrame
        """
        result_df = df.copy()
        successful_extractions = 0
        result_df['AB_翻译'] = None
        
        print(f"开始预处理kw为空的行，共 {len(result_df)} 行数据...")
        
        for idx, row in result_df.iterrows():
            ab_value = row[ab_column] if ab_column in result_df.columns else None
            
            # 检查AB是否有效
            if (ab_value is not None and 
                isinstance(ab_value, str) and 
                ab_value.strip() and 
                ab_value.strip() != 'NaN' and 
                ab_value.strip() != 'None'):
                    
                extracted_keywords = self.llm_translate(ab_value)
                    
                if extracted_keywords:
                    result_df.at[idx, 'AB_翻译'] = extracted_keywords
                    successful_extractions += 1
                    print(f"第 {idx} 行ab翻译成功")
                else:
                    print(f"第 {idx} 行ab翻译失败")
        
        print(f"预处理完成: 成功提取 {successful_extractions} 个")
        return result_df
    




# 使用示例
if __name__ == "__main__":
    # 创建示例数据
    df = pd.read_excel("D:/research/2025/LLM赋能KG/文献数据/wos/数据清洗/wos_origin_去重后20260121.xlsx")
    
    traslater = AB_translate()
    
    df_kw_translate = traslater.preprocess_translate(df,'AB-摘要')
    
    df_kw_translate.to_excel("D:/research/2025/LLM赋能KG/文献数据/wos/数据清洗/wos_origin_20260127_ab_translate.xlsx", index=False)
