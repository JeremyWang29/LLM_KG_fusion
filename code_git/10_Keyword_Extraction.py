# -*- coding: utf-8 -*-
"""
Created on Fri Jan 30 18:22:36 2026

@author: 57806
"""

import pandas as pd
from typing import Tuple
import json
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
from retry import retry
import threading
from tqdm import tqdm
import time
import concurrent.futures
import re
import numpy as np
from typing import Set, List, Dict, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import requests
import threading
from openai import OpenAI
import pandas as pd
import spacy
import re
from typing import List, Set
import numpy as np
import os


def compare_keyword_columns(df: pd.DataFrame, 
                          ab_col: str = 'kw_from_ab', 
                          de_col: str = 'kw_from_DE') -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    比较两列关键词的差异，返回两个差集DataFrame
    
    参数:
    df: 包含关键词列的DataFrame
    ab_col: AB列列名
    de_col: DE列列名
    
    返回:
    Tuple[pd.DataFrame, pd.DataFrame]: 
        - 第一个DataFrame: AB有但DE没有的关键词
        - 第二个DataFrame: DE有但AB没有的关键词
    """
    
    def split_keywords_to_set(keyword_str):
        """将分号分隔的关键词字符串转换为集合"""
        if pd.isna(keyword_str) or not isinstance(keyword_str, str):
            return set()
        # 按分号分割，去除空格和空字符串
        keywords = [kw.strip() for kw in keyword_str.split(';') if kw.strip()]
        return set(keywords)
    
    # 存储结果的列表
    ab_only_results = []
    de_only_results = []
    all_k_results = []
    
    for idx, row in df.iterrows():
        # 获取两列的关键词集合
        ab_keywords = split_keywords_to_set(row[ab_col])
        de_keywords = split_keywords_to_set(row[de_col])
        
        
        # 计算差集
        ab_only = ab_keywords - de_keywords  # AB有但DE没有
        de_only = de_keywords - ab_keywords  # DE有但AB没有
        all_k = ab_keywords | de_keywords
        
        # 将结果转换为分号分隔的字符串
        ab_only_str = '; '.join(sorted(ab_only)) if ab_only else ''
        de_only_str = '; '.join(sorted(de_only)) if de_only else ''
        all_k_str = '; '.join(sorted(all_k)) if de_only else ''
        
        # 添加到结果列表，保留原始索引
        ab_only_results.append(ab_only_str)
        
        de_only_results.append(de_only_str)
        
        all_k_results.append(all_k_str)
    
    
    return ab_only_results, de_only_results,all_k_results



class KeywordGenerator:
    def __init__(self, api_key="sk-51f12b12f28d44ef8a95cc6d30ebbea3", base_url="https://dashscope.aliyuncs.com/compatible-mode/v1", model="qwen3-max", max_workers=5):
        """
        初始化关键词清洗器
        """
        self.concept_groups = {}
        self.semaphore = threading.Semaphore(max_workers)  # 控制并发数
        self.lock = threading.Lock()  # 用于线程安全打印
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.new_abbreviations = {}  # 存储新发现的缩写词映射
        self.max_workers = max_workers  # 保存最大工作线程数

    @retry(tries=3, delay=1, backoff=2)
    def query_keyword(self, ab_text: str, all_k: str, min_keywords: int = 2, max_keywords: int = 10):
        """提取关键词"""
        if not ab_text or not isinstance(ab_text, str) or not ab_text.strip():
            return None
            
        prompt = f"""
        请从以下摘要中提取{min_keywords}到{max_keywords}个最佳关键词，参考关键词如下：{all_k}
        要求：
        1. 只返回关键词，用英文分号分隔，示例：Agricultural products; Standardization; Knowledge engineering; Large models; Retrieval augmentation
        2. 关键词应准确反映摘要的核心内容
        3. 不要任何解释或额外文本
        4. 仅在少量document中出现的长关键词需要拆分，如BERT-MaskAttention-BiLSTM-CRF，需拆分为BERT; Mask Attention; BiLSTM; CRF
        5. 关键词除了常用固定定语+名词（如large language model）外，名词前的定语需要有实际意义，不能是无意义的定语，如"old"、"novel"、"new"等
        6. 同一概念下，表述需要统一，如"large language model"和"large language models"应统一为"large language model"       
        
        摘要：
        {ab_text[:2000]}  # 限制长度避免token超限
        """
        
        messages = [
            {
                "role": "system",
                "content": """你是一个知识图谱领域专业的关键词提取助手，专门从学术摘要中提取关键词。只返回用分号分隔的关键词列表，不要任何其他文本。
                参考样例：
                样例1：
                摘要：To address the diverse nature of specialty agricultural product standardization, its complex and cumbersome development process, and lengthy drafting cycles, while simultaneously tackling challenges such as outdated standardization documents and hallucinations caused by general large language models' delayed access to agricultural domain information. This study constructs a multi-stage cascaded large language model based on a hybrid retrieval-augmented mechanism. The model comprises three core modules: (1) A multi-source retrieval augmentation module that achieves comprehensive external knowledge acquisition through vector retrieval, keyword retrieval, and knowledge graph retrieval branches; (2) A knowledge fusion module that filters redundant information using inverse ranking fusion and graph structure pruning methods to achieve precise injection of high-quality knowledge; (3) A domain adaptation module that enhances the model's understanding of agricultural terminology through vertical domain fine-tuning. Experimental results show that in the standardization document summarization task, the model achieves chrF, BERTscore, and Gscore metrics of 34.85, 74.88, and 39.85, respectively, representing improvements of 59.52%, 35.28%, and 72.84% over the BART baseline model, and 58.54%, 24.25%, and 59.54% over the T5 model. This study enriches the theoretical foundation of large language models in agriculture and provides intelligent technical support for specialty agricultural product standardization development.
                抽取关键词为：agricultural terminology; domain adaptation; fine tuning; knowledge fusion; knowledge graph; large language model; retrieval augment generation; specialty agricultural product; standardization; vector retrieval
                
                样例2：
                摘要：Relation extraction, a fundamental task in natural language processing, aims to extract entity triples from unstructured data. These triples can then be used to build a knowledge graph. Recently, pre-training models that have learned prior semantic and syntactic knowledge, such as BERT and ERNIE, have enhanced the performance of relation extraction tasks. However, previous research has mainly focused on sequential or structural data alone, such as the shortest dependency path, ignoring the fact that fusing sequential and structural features may improve the classification performance. This study proposes a concise approach using the fused features for the relation extraction task. Firstly, for the sequential data, we verify in detail which of the generated representations can effectively improve the performance. Secondly, inspired by the pre-training task of next-sentence prediction, we propose a concise relation extraction approach based on the fusion of sequential and structural features using the pre-training model ERNIE. The experiments were conducted on the SemEval 2010 Task 8 dataset and the results show that the proposed method can improve the F1 value to 0.902.
                抽取关键词为：ernie; f1 score; feature fusion; knowledge graph; pre training model; pretrained language model; relation extraction; semeval 2010 task 8; sequential feature; structural feature                
                
                样例3：
                摘要：In recent years, the emergence of large-scale language models, such as ChatGPT, has presented significant challenges to research on knowledge graphs and knowledge-based reasoning. As a result, the direction of research on knowledge reasoning has shifted. Two critical issues in knowledge reasoning research are the algorithm of the model itself and the selection of paths. Most studies utilize LSTM as the path encoder and memory module. However, when processing long sequence data, LSTM models may encounter the problem of long-term dependencies, where memory units of the model may decay gradually with an increase in time steps, leading to forgetting earlier input information. This can result in a decline in the performance of the LSTM model in long sequence data. Additionally, as the data volume and network depth increase, there is a risk of gradient disappearance. This study improved and optimized the LSTM model to effectively address the problems of gradient explosion and gradient disappearance. An attention layer was employed to alleviate the issue of long-term dependencies, and ConvR embedding was used to guide path selection and action pruning in the reinforcement learning inference model. The overall model achieved excellent reasoning results.
                抽取关键词为：attention mechanism; convr embed; gradient disappearance; knowledge reasoning; large language model; long term dependency; lstm; model optimization; path selection; reasoning knowledge; reinforcement learning

                样例4：
                摘要：In commercial aircraft manufacturing, process planning serves as a crucial bridge between design and production, ensuring the accurate realization of design concepts and significantly improving manufacturing efficiency and product quality. With the development of knowledge graph technologies, significant progress has been made in using historical process documentation for commercial aircraft manufacturing process planning. However, traditional deep learning-based methods for constructing knowledge graph heavily rely on manual object selection and label assignment, making the process highly time-consuming. Additionally, the methods often face challenges in the field of process planning, including low domain-specific terminology recognition rates and incomplete entity extraction. To tackle these challenges, this paper introduces a hybrid approach that integrates large and small language models to construct an aircraft process planning knowledge graph. Initially, clustering-based multi-agent approach is employed to pre-annotate the process planning dataset, with domain experts re-annotate the defect data to create a high-quality process planning dataset. Subsequently, a knowledge extraction framework for aircraft process planning, KE-LSM, was constructed using the small language model trained on this dataset, together with the LLM. Experimental results show that KE-LSM outperforms existing named entity recognition models. Finally, KE-LSM is applied in a commercial aircraft manufacturing company, accompanied by the development of a prototype system designed to facilitate intelligent process planning. It is hoped that the research can provide valuable insights and support for the application of LLM-based solutions in the field of aircraft manufacturing.
                抽取关键词为：aircraft manufacture; cluster base multiagent; intelligent process plan; knowledge graph; large language model; name entity recognition; process planning; small language model
                
                样例5：
                摘要：Objectives Biomedical Knowledge Graphs play a pivotal role in various biomedical research domains. Concurrently, term clustering emerges as a crucial step in constructing these knowledge graphs, aiming to identify synonymous terms. Due to a lack of knowledge, previous contrastive learning models trained with Unified Medical Language System (UMLS) synonyms struggle at clustering difficult terms and do not generalize well beyond UMLS terms. In this work, we leverage the world knowledge from large language models (LLMs) and propose Contrastive Learning for Representing Terms via Explanations (CoRTEx) to enhance term representation and significantly improves term clustering.Materials and Methods The model training involves generating explanations for a cleaned subset of UMLS terms using ChatGPT. We employ contrastive learning, considering term and explanation embeddings simultaneously, and progressively introduce hard negative samples. Additionally, a ChatGPT-assisted BIRCH algorithm is designed for efficient clustering of a new ontology.Results We established a clustering test set and a hard negative test set, where our model consistently achieves the highest F1 score. With CoRTEx embeddings and the modified BIRCH algorithm, we grouped 35 580 932 terms from the Biomedical Informatics Ontology System (BIOS) into 22 104 559 clusters with O(N) queries to ChatGPT. Case studies highlight the model's efficacy in handling challenging samples, aided by information from explanations.Conclusion By aligning terms to their explanations, CoRTEx demonstrates superior accuracy over benchmark models and robustness beyond its training set, and it is suitable for clustering terms for large-scale biomedical ontologies.
                抽取关键词为：biomedical knowledge graph;term cluster; birch algorithm; contrastive learning; cortex; explanation generation; large language model; ontology cluster; term cluster; unify medical language system
                
                """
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
                    extra_body={"enable_thinking":True},
                    temperature=0.1,
                    timeout=600
                )
                
                result = response.choices[0].message.content.strip()
                keywords = [kw.strip() for kw in result.split(';') if kw.strip()]
                
                if len(keywords) < min_keywords:
                    print(f"警告：提取的关键词数量不足{min_keywords}个，只有{len(keywords)}个")
                    return None
                
                if len(keywords) > max_keywords:
                    keywords = keywords[:max_keywords]
                
                return '; '.join(keywords)
                
            except Exception as e:
                with self.lock:
                    print(f"处理 '{ab_text}' 时出错: {str(e)}")
                return None

    def _process_single_row(self, args):
        """处理单行数据的内部方法，用于多线程调用"""
        idx, row, ab_column, kw_pre = args
        ab_value = row[ab_column] if ab_column in row.index else None
        kw_pre_value = row[kw_pre] if kw_pre in row.index else None
        
        if (ab_value is not None and 
            isinstance(ab_value, str) and 
            ab_value.strip() and 
            ab_value.strip() != 'NaN' and 
            ab_value.strip() != 'None'):
            
            with self.lock:
                print(f"第 {idx} 行从AB提取关键词...")
                
            extracted_keywords = self.query_keyword(ab_value, all_k=kw_pre_value)
            
            if extracted_keywords:
                with self.lock:
                    print(f"第 {idx} 行成功提取关键词: {extracted_keywords}")
                return idx, extracted_keywords
            else:
                with self.lock:
                    print(f"第 {idx} 行关键词提取失败")
        
        return idx, None

    def preprocess_keyword(self, df, ab_column='AB', kw_pre='all_k') -> pd.DataFrame:
        """
        预处理DE为空的情况，从AB提取关键词（多线程版本）
        
        参数:
        df: pandas DataFrame
        ab_column: str, AB列名
        kw_pre: str, 参考关键词列名
        
        返回:
        pd.DataFrame: 预处理后的DataFrame
        """
        result_df = df.copy()
        result_df['kw_v2'] = None
        
        print(f"开始预处理kw为空的行，共 {len(result_df)} 行数据，使用 {self.max_workers} 个线程...")
        
        # 准备多线程处理的数据[6](@ref)
        tasks = []
        for idx, row in result_df.iterrows():
            ab_value = row[ab_column] if ab_column in result_df.columns else None
            kw_pre_value = row[kw_pre] if kw_pre in result_df.columns else None
            
            if (ab_value is not None and 
                isinstance(ab_value, str) and 
                ab_value.strip() and 
                ab_value.strip() != 'NaN' and 
                ab_value.strip() != 'None'):
                tasks.append((idx, row, ab_column, kw_pre))
        
        # 使用ThreadPoolExecutor进行多线程处理[2,6](@ref)
        successful_extractions = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # 提交所有任务
            future_to_idx = {executor.submit(self._process_single_row, task): task[0] for task in tasks}
            
            # 收集结果
            for future in concurrent.futures.as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    result_idx, keywords = future.result()
                    if keywords is not None:
                        result_df.at[result_idx, 'kw_v2'] = keywords
                        successful_extractions += 1
                except Exception as exc:
                    with self.lock:
                        print(f'第 {idx} 行生成异常: {exc}')
        
        print(f"预处理完成: 成功提取 {successful_extractions} 个关键词")
        return result_df

class KeywordLemmatizer:
    def __init__(self, model_name='en_core_web_sm'):
        """
        初始化关键词词形还原器
        
        参数:
        model_name: str, spaCy模型名称
        """
        try:
            self.nlp = spacy.load(model_name, disable=['parser', 'ner'])
            print(f"成功加载spaCy模型: {model_name}")
        except OSError:
            print(f"模型 {model_name} 未找到，正在下载...")
            import os
            os.system(f"python -m spacy download {model_name}")
            self.nlp = spacy.load(model_name, disable=['parser', 'ner'])
    
    def lemmatize_keyword(self, keyword: str) -> str:
        """
        对单个关键词进行词形还原
        
        参数:
        keyword: str, 原始关键词
        
        返回:
        str: 词形还原后的关键词
        """
        if not isinstance(keyword, str) or not keyword.strip():
            return keyword
        
        # 使用spaCy处理关键词
        doc = self.nlp(keyword.strip())
        
        # 获取每个token的词元并组合
        lemmas = [token.lemma_.lower() for token in doc if not token.is_punct and not token.is_space]
        
        return ' '.join(lemmas) if lemmas else keyword
    
    def process_de_column(self, df, de_column='kw', batch_size=1000) -> pd.DataFrame:
        """
        处理DataFrame的DE列，进行词形还原
        
        参数:
        df: pandas DataFrame, 包含DE列的数据框
        de_column: str, 要处理的列名
        batch_size: int, 批处理大小
        
        返回:
        pd.DataFrame: 处理后的DataFrame
        """
        if de_column not in df.columns:
            raise ValueError(f"列 '{de_column}' 不存在于DataFrame中")
        
        # 创建副本以避免修改原数据
        result_df = df.copy()
        
        print(f"开始处理列 '{de_column}'，共 {len(result_df)} 行数据...")
        
        # 处理DE列中的每个单元格
        processed_keywords = []
        
        for i, text in enumerate(result_df[de_column]):
            if pd.isna(text) or not isinstance(text, str) or not text.strip():
                processed_keywords.append("")
                continue
            
            try:
                # 按分号分割关键词
                keywords = [k.strip() for k in str(text).split(';') if k.strip()]
                
                # 对每个关键词进行词形还原
                lemmatized_keywords = []
                for keyword in keywords:
                    lemmatized = self.lemmatize_keyword(keyword)
                    if lemmatized:  # 确保不是空字符串
                        lemmatized_keywords.append(lemmatized)
                
                # 重新组合为分号分隔的字符串
                processed_text = '; '.join(lemmatized_keywords)
                processed_keywords.append(processed_text)
                
            except Exception as e:
                print(f"处理第 {i} 行时出错: {e}")
                processed_keywords.append(text)  # 出错时保留原文本
            
            # 进度显示
            if (i + 1) % 100 == 0:
                print(f"已处理 {i + 1}/{len(result_df)} 行")
        
        # 更新DE列
        result_df[de_column] = processed_keywords
        
        print("词形还原处理完成！")
        return result_df
    
    def advanced_lemmatization(self, df, de_column='kw', remove_stopwords=False, 
                             remove_punctuation=True, min_word_length=2) -> pd.DataFrame:
        """
        高级词形还原处理，包含更多选项
        
        参数:
        df: pandas DataFrame
        de_column: str, 要处理的列名
        remove_stopwords: bool, 是否移除停用词
        remove_punctuation: bool, 是否移除标点
        min_word_length: int, 最小单词长度
        
        返回:
        pd.DataFrame: 处理后的DataFrame
        """
        result_df = df.copy()
        processed_keywords = []
        
        for i, text in enumerate(result_df[de_column]):
            if pd.isna(text) or not isinstance(text, str) or not text.strip():
                processed_keywords.append("")
                continue
            
            try:
                keywords = [k.strip() for k in str(text).split(';') if k.strip()]
                lemmatized_keywords = []
                
                for keyword in keywords:
                    # 使用spaCy处理
                    doc = self.nlp(keyword.strip())
                    
                    # 处理每个token
                    tokens = []
                    for token in doc:
                        # 跳过空格
                        if token.is_space:
                            continue
                        
                        # 跳过标点
                        if remove_punctuation and token.is_punct:
                            continue
                        
                        # 跳过停用词
                        if remove_stopwords and token.is_stop:
                            continue
                        
                        # 跳过过短的单词
                        if len(token.lemma_) < min_word_length:
                            continue
                        
                        tokens.append(token.lemma_.lower())
                    
                    if tokens:
                        lemmatized_keywords.append(' '.join(tokens))
                
                processed_text = '; '.join(lemmatized_keywords)
                processed_keywords.append(processed_text)
                
            except Exception as e:
                print(f"高级处理第 {i} 行时出错: {e}")
                processed_keywords.append(text)
        
        result_df[de_column] = processed_keywords
        return result_df

def extract_specific_section(text):
    """
    从文本中提取特定部分（根据之前的逻辑）
    """
    if not isinstance(text, str) or pd.isna(text):
        return text
    
    parts = re.split(r'/', text)
    parts = [part.strip() for part in parts if part.strip()]
    
    if len(parts) >= 3:
        return parts[-2].strip()
    elif len(parts) == 2:
        return parts[0].strip()
    else:
        return text.strip()
    
class KeywordCleaner:
    def __init__(self, abbreviation_file_path=None, api_key="sk-51f12b12f28d44ef8a95cc6d30ebbea3",base_url="https://dashscope.aliyuncs.com/compatible-mode/v1" , model="qwen-plus", max_workers=5):
        """
        初始化关键词清洗器
        
        参数:
        abbreviation_file_path: str, 缩写映射表Excel文件路径
        """
        self.concept_groups = {}
        self.abbreviation_map = {}
        self.abbreviation_file_path = abbreviation_file_path
        self.semaphore = threading.Semaphore(max_workers)  # 控制并发数
        self.lock = threading.Lock()  # 用于线程安全打印
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.new_abbreviations = {}  # 存储新发现的缩写词映射
        
        # 如果提供了缩写文件路径，则加载缩写映射表
        if abbreviation_file_path:
            self._load_abbreviation_map(abbreviation_file_path)
    
    def _load_abbreviation_map(self, file_path):
        """
        从Excel文件加载缩写映射表
        
        参数:
        file_path: str, Excel文件路径
        """
        try:
            # 读取Excel文件
            if os.path.exists(file_path):
                df = pd.read_excel(file_path)
                print(f"成功加载缩写映射表，共 {len(df)} 条记录")
                
                # 检查列名，适应不同的列名格式
                abbrev_col = None
                full_form_col = None
                
                for col in df.columns:
                    if 'abbrev' in col.lower() or '缩写' in col or 'short' in col.lower():
                        abbrev_col = col
                    elif 'full' in col.lower() or '全称' in col or 'expansion' in col.lower():
                        full_form_col = col
                
                # 如果没找到特定列名，使用前两列
                if abbrev_col is None and len(df.columns) >= 2:
                    abbrev_col = df.columns[0]
                    full_form_col = df.columns[1]
                
                if abbrev_col is not None and full_form_col is not None:
                    # 构建缩写映射字典
                    for _, row in df.iterrows():
                        abbrev = str(row[abbrev_col]).strip()
                        full_form = str(row[full_form_col]).strip()
                        if abbrev and full_form and abbrev != 'nan' and full_form != 'nan':
                            self.abbreviation_map[abbrev] = full_form
                    
                    print(f"成功加载 {len(self.abbreviation_map)} 个缩写映射")
                else:
                    print("警告：未找到合适的列名，使用内置缩写表")
                    self._load_default_abbreviations()
            else:
                print("警告：缩写映射表文件不存在，使用内置缩写表")
                self._load_default_abbreviations()
                
        except Exception as e:
            print(f"加载缩写映射表失败: {e}，使用内置缩写表")
            self._load_default_abbreviations()
    
    def _save_new_abbreviations(self):
        """
        将新发现的缩写词保存到缩写词表
        """
        if not self.new_abbreviations:
            print("没有新的缩写词需要保存")
            return
            
        try:
            # 检查文件是否存在
            if os.path.exists(self.abbreviation_file_path):
                # 读取现有数据
                existing_df = pd.read_excel(self.abbreviation_file_path)
                
                # 确定列名
                abbrev_col = None
                full_form_col = None
                
                for col in existing_df.columns:
                    if 'abbrev' in col.lower() or '缩写' in col or 'short' in col.lower():
                        abbrev_col = col
                    elif 'full' in col.lower() or '全称' in col or 'expansion' in col.lower():
                        full_form_col = col
                
                # 如果没找到特定列名，使用前两列
                if abbrev_col is None and len(existing_df.columns) >= 2:
                    abbrev_col = existing_df.columns[0]
                    full_form_col = existing_df.columns[1]
                
                # 创建新数据
                new_data = []
                for abbrev, full_form in self.new_abbreviations.items():
                    # 检查是否已存在
                    if abbrev not in existing_df[abbrev_col].values:
                        new_data.append({abbrev_col: abbrev, full_form_col: full_form})
                
                if new_data:
                    # 追加新数据
                    new_df = pd.DataFrame(new_data)
                    updated_df = pd.concat([existing_df, new_df], ignore_index=True)
                    updated_df.to_excel(self.abbreviation_file_path, index=False)
                    print(f"成功保存 {len(new_data)} 个新缩写词到 {self.abbreviation_file_path}")
                else:
                    print("所有新缩写词已存在于表中，无需重复保存")
            else:
                # 创建新文件
                new_data = []
                for abbrev, full_form in self.new_abbreviations.items():
                    new_data.append({'缩写': abbrev, '全称': full_form})
                
                new_df = pd.DataFrame(new_data)
                new_df.to_excel(self.abbreviation_file_path, index=False)
                print(f"成功创建缩写词表并保存 {len(new_data)} 个新缩写词到 {self.abbreviation_file_path}")
                
        except Exception as e:
            print(f"保存新缩写词失败: {e}")
    
    def _load_default_abbreviations(self):
        """加载默认的缩写映射表"""
        common_abbreviations = {
            'LLMs': 'Large Language Model',
            'AI': 'Artificial Intelligence',
            'AGI': 'Artificial General Intelligence',
            'ANI': 'Artificial Narrow Intelligence',
            'AIGC': 'AI Generated Content',
            'ML': 'Machine Learning',
            'DL': 'Deep Learning',
            'LLM': 'Large Language Model',
            'PTM': 'Pre-trained Model',
            'ANN': 'Artificial Neural Network',
            'CNN': 'Convolutional Neural Network',
            'RNN': 'Recurrent Neural Network',
            'LSTM': 'Long Short-Term Memory',
            'GRU': 'Gated Recurrent Unit',
            'MLP': 'Multilayer Perceptron',
            'BERT': 'Bidirectional Encoder Representations from Transformers',
            'GPT': 'Generative Pre-trained Transformer',
            'GAN': 'Generative Adversarial Networks',
            'ViT': 'Vision Transformer',
            'CLIP': 'Contrastive Language-Image Pre-training',
            'SAM': 'Segment Anything Model',
            'DINO': 'DIstilled VOcational Network',
            'T5': 'Text-to-Text Transfer Transformer',
            'BART': 'Bidirectional and Auto-Regressive Transformers',
            'RoBERTa': 'Robustly Optimized Bidirectional Encoder Representations from Transformers Pretraining Approach',
            'ALBERT': 'A Lite Bidirectional Encoder Representations from Transformers',
            'DistilBERT': 'Distilled Bidirectional Encoder Representations from Transformers',
            'XLM-R': 'Cross-lingual Language Model Pretraining',
            'DeBERTa': 'Decoding-enhanced Bidirectional Encoder Representations from Transformers with Disentangled Attention',
            'FNet': 'Fast Neural Network',
            'Pegasus': 'Pre-training with Extracted Gap-sentences for Abstractive Summarization',
            'M2M-100': 'Multilingual-to-Multilingual Translation',
            'DINOv2': 'Self-supervised Vision Transformer',
            'SFT': 'Supervised Fine-Tuning',
            'RLHF': 'Reinforcement Learning from Human Feedback',
            'PEFT': 'Parameter-Efficient Fine-Tuning',
            'LoRA': 'Low Rank Adaptation',
            'QLoRA': 'Quantitative Low Rank Adaptation',
            'PPO': 'Proximal Policy Optimization',
            'DPO': 'Direct Preference Optimization',
            'NLP': 'Natural Language Processing',
            'NLU': 'Natural Language Understanding',
            'NLG': 'Natural Language Generation',
            'NER': 'Named Entity Recognition',
            'POS': 'Part-of-Speech Tagging',
            'SRL': 'Semantic Role Labeling',
            'MT': 'Machine Translation',
            'NMT': 'Neural Machine Translation',
            'ASR': 'Automatic Speech Recognition',
            'TTS': 'Text-to-Speech',
            'STT': 'Speech-to-Text',
            'OCR': 'Optical Character Recognition',
            'RAG': 'Retrieval-Augmented Generation',
            'COT': 'Chain of Thought',
            'ToT': 'Tree of Thoughts',
            'ICL': 'In-Context Learning',
            'AIoT': 'Artificial Intelligence of Things',
            'AR': 'Augmented Reality',
            'VR': 'Virtual Reality',
            'MR': 'Mixed Reality',
            'IoT': 'Internet of Things',
            'IIoT': 'Industrial Internet of Things',
            'MLOps': 'Machine Learning Operations',
            'AIOps': 'Artificial Intelligence for IT Operations',
            'AutoML': 'Automated Machine Learning',
            'HPC': 'High-Performance Computing',
            'GPU': 'Graphics Processing Unit',
            'TPU': 'Tensor Processing Unit',
            'FPGA': 'Field-Programmable Gate Array',
            'ASIC': 'Application-Specific Integrated Circuit',
        }
        self.abbreviation_map = common_abbreviations

    def _extract_keywords_from_ab(self, ab_text: str, min_keywords: int = 2, max_keywords: int = 10) -> Optional[str]:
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
        请请严格按以下步骤处理输入的摘要文本，从中提取{min_keywords}到{max_keywords}个关键词：

    1. **理解内容**：通读摘要，准确把握核心主题、关键实体（人名、机构、地点、技术名词等）、主要事件/结论/方法；
    2. **提取关键词**：
        - 仅提取实质性强、信息密度高、不可省略的词语或短语；
        - 优先保留术语性名词短语（2-4字为主，可含必要修饰），尤其与knowledge graph和llm相关的前置修饰，需结合摘要确定是否保留，如ontological knowledge graph、static knowledge graph、dynamic knowledge graph、temporal knowledge graph、event knowledge graph、named entity recognition、zero shot learning等；
        - 若摘要涉及多主题，请确保覆盖所有主干维度；
        - 按重要性降序排列；
        - 不要任何解释或额外文本
    3. **输出格式**：只返回关键词，用英文分号分隔，示例：Agricultural products; Standardization; Knowledge engineering; Large models; Retrieval augmentation
        
        摘要：
        {ab_text[:2000]}  # 限制长度避免token超限
        """
        
        messages = [
            {
                "role": "system",
                "content": "你是一个知识图谱领域专业的关键词提取助手，专门从学术摘要中提取关键词。只返回用分号分隔的关键词列表，不要任何其他文本。"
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
                    extra_body={"enable_thinking":True},                
                    temperature=0.1,
                    max_tokens=500,
                    timeout=60
                )
            
            result = response.choices[0].message.content.strip()
            
            # 清理结果，确保是有效的关键词列表
            keywords = [kw.strip() for kw in result.split(';') if kw.strip()]
            
            # 验证关键词数量和质量
            if len(keywords) < min_keywords:
                print(f"警告：提取的关键词数量不足{min_keywords}个，只有{len(keywords)}个")
                return None
            
            # 限制最大数量
            if len(keywords) > max_keywords:
                keywords = keywords[:max_keywords]
            
            # 返回分号分隔的字符串
            return '; '.join(keywords)
            
        except Exception as e:
            print(f"从AB提取关键词失败: {e}")
            return None
    
    def preprocess_empty(self, df, ab_column='AB') -> pd.DataFrame:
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
        empty_de_count = 0
        successful_extractions = 0
        result_df['kw'] = None
        
        print(f"开始预处理kw为空的行，共 {len(result_df)} 行数据...")
        
        for idx, row in result_df.iterrows():
            ab_value = row[ab_column] if ab_column in result_df.columns else None
            
            # 检查AB是否有效
            if (ab_value is not None and 
                isinstance(ab_value, str) and 
                ab_value.strip() and 
                ab_value.strip() != 'NaN' and 
                ab_value.strip() != 'None'):
                    
                print(f"第 {idx} 行DE为空，尝试从AB提取关键词...")
                extracted_keywords = self._extract_keywords_from_ab(ab_value)
                    
                if extracted_keywords:
                    result_df.at[idx, 'kw'] = extracted_keywords
                    successful_extractions += 1
                    print(f"第 {idx} 行成功提取关键词: {extracted_keywords}")
                else:
                    print(f"第 {idx} 行关键词提取失败")
        
        print(f"预处理完成: 发现 {empty_de_count} 个空DE，成功提取 {successful_extractions} 个")
        return result_df
    
    def step1_split_and_clean(self, df, de_column='kw'):
        """第一步：按分号分裂并清洗关键词"""
        cleaned_keywords = []
        
        for text in df[de_column]:
            if pd.isna(text):
                cleaned_keywords.append([])
                continue
                
            # 转换为字符串并按分号分裂
            text_str = str(text)
            keywords = text_str.split(';')
            
            # 对每个关键词进行strip清洗
            cleaned = [keyword.strip() for keyword in keywords if keyword.strip()]
            cleaned_keywords.append(cleaned)
        
        return cleaned_keywords
    
    def step2_abbreviation_expansion(self, all_keywords: List[str]) -> Set[str]:
        """第二步：先根据映射表扩展，未匹配的用大模型查询全大写缩写"""
        # 识别全大写的单词（长度>=2，避免单个字母）
        uppercase_pattern = re.compile(r'\b[A-Z]{2,}\b')
        abbreviations = set()
        
        # 收集所有全大写单词
        for keyword in all_keywords:
            matches = uppercase_pattern.findall(keyword)
            abbreviations.update(matches)
        
        print(f"识别到的全大写缩写: {list(abbreviations)}")
        
        # 使用缩写映射表进行扩展，未匹配的用大模型查询
        expanded_keywords = self._expand_abbreviations_with_llm_fallback(abbreviations)
        
        # 替换缩写并小写化
        processed_keywords = set()
        for keyword in all_keywords:
            # 替换缩写
            expanded_keyword = keyword
            for abbrev, full_form in expanded_keywords.items():
                # 使用单词边界确保完整匹配
                expanded_keyword = re.sub(r'\b' + re.escape(abbrev) + r'\b', full_form, expanded_keyword)
            
            # 小写化
            lower_keyword = expanded_keyword.lower()
            if lower_keyword.strip():
                processed_keywords.add(lower_keyword)
        
        return processed_keywords
    
    def _expand_abbreviations_with_llm_fallback(self, abbreviations: Set[str]) -> Dict[str, str]:
        """先使用映射表扩展缩写，未匹配的用大模型查询"""
        expansion_map = {}
        unresolved_abbrevs = set()
        
        # 第一步：使用映射表查询
        for abbrev in abbreviations:
            if abbrev in self.abbreviation_map:
                expansion_map[abbrev] = self.abbreviation_map[abbrev]
                print(f"映射表扩展: {abbrev} -> {self.abbreviation_map[abbrev]}")
            else:
                unresolved_abbrevs.add(abbrev)
        
        # 第二步：对大模型查询进行错误处理
        if unresolved_abbrevs:
            print(f"开始使用大模型查询 {len(unresolved_abbrevs)} 个未匹配缩写...")
            llm_expansions = self._query_llm_for_abbreviations(unresolved_abbrevs)
            
            # 合并结果
            for abbrev in unresolved_abbrevs:
                if abbrev in llm_expansions and llm_expansions[abbrev]:
                    expansion_map[abbrev] = llm_expansions[abbrev]
                    print(f"大模型扩展: {abbrev} -> {llm_expansions[abbrev]}")
                    
                    # 记录新发现的缩写词
                    if abbrev not in self.abbreviation_map:
                        self.new_abbreviations[abbrev] = llm_expansions[abbrev]
                else:
                    expansion_map[abbrev] = abbrev  # 保持原样
                    print(f"未找到扩展: {abbrev} -> 保持原样")
        
        return expansion_map
    
    def _query_llm_for_abbreviations(self, abbreviations: Set[str]) -> Dict[str, str]:
        """使用大模型批量查询缩写全称"""
        expansions = {}
        
        # 分批处理避免请求过大
        abbrev_list = list(abbreviations)
        batch_size = 10
        
        for i in range(0, len(abbrev_list), batch_size):
            batch = abbrev_list[i:i + batch_size]
            batch_expansions = self._process_batch_with_llm(batch)
            expansions.update(batch_expansions)
        
        return expansions
    
    def _process_batch_with_llm(self, batch: List[str]) -> Dict[str, str]:
        """使用大模型处理一批缩写查询"""
        batch_expansions = {}
        
        # 为批量查询优化提示词
        abbreviations_str = ", ".join(batch)
        prompt = f"""
        请为以下缩写提供在知识图谱与大语言模型领域的全称，直接返回JSON格式：
        {{"abbreviation": "full_name"}}
        
        缩写列表: {abbreviations_str}
        
        要求：
        1. 只返回JSON格式，不要其他解释
        2. 如果不确定或不是该领域缩写，使用原缩写作为值
        3. 每个缩写都要有对应的全称或原缩写
        """
        
        messages = [
            {
                "role": "system", 
                "content": "你是一个专业的术语翻译助手，专门处理知识图谱和LLM领域的缩写扩展。"
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
        
        with self.semaphore:
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.1,
                    timeout=60
                )
                
                result_text = response.choices[0].message.content.strip()
                
                # 解析JSON结果
                try:
                    result_dict = json.loads(result_text)
                    for abbrev, full_name in result_dict.items():
                        if abbrev in batch and full_name and full_name != abbrev:
                            batch_expansions[abbrev] = full_name
                except json.JSONDecodeError:
                    # JSON解析失败，使用单条查询回退
                    print("批量查询失败，回退到单条查询...")
                    for abbrev in batch:
                        single_result = self._query_single_abbreviation(abbrev)
                        if single_result:
                            batch_expansions[abbrev] = single_result
                
            except Exception as e:
                with self.lock:
                    print(f"批量查询出错: {str(e)}，使用单条查询回退")
                for abbrev in batch:
                    single_result = self._query_single_abbreviation(abbrev)
                    if single_result:
                        batch_expansions[abbrev] = single_result
        
        return batch_expansions
    
    def _query_single_abbreviation(self, abbrev: str) -> str:
        """单条缩写查询的备用方法"""
        prompt = f"请直接返回这个缩写在知识图谱与大语言模型领域的全称，如BERT缩写，对应Bidirectional Encoder Representations from Transformers，如未检索到或不确定，则返回原缩写 '{abbrev}'，不要任何解释"
        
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
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.1,
                timeout=30
            )
            
            full_name = response.choices[0].message.content.strip()
            full_name = full_name.replace('"', '').replace("'", "").split('\n')[0]
            
            # 验证结果有效性
            if full_name and full_name != abbrev and len(full_name) < 100:
                return full_name
            else:
                return None
                
        except Exception as e:
            with self.lock:
                print(f"单条查询 '{abbrev}' 时出错: {str(e)}")
            return None
    
    def step3_similarity_clustering(self, keywords_set: Set[str], similarity_threshold: float = 0.8) -> Dict[str, str]:
        """第三步：计算相似度并分组"""
        if len(keywords_set) == 0:
            return {}
        
        keywords_list = list(keywords_set)
        
        # 使用TF-IDF向量化
        vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4))
        try:
            tfidf_matrix = vectorizer.fit_transform(keywords_list)
            
            # 计算余弦相似度
            similarity_matrix = cosine_similarity(tfidf_matrix)
            
            # 分组逻辑
            concept_groups = {}
            used_indices = set()
            
            for i, keyword in enumerate(keywords_list):
                if i in used_indices:
                    continue
                    
                # 找到相似的关键词
                similar_indices = np.where(similarity_matrix[i] > similarity_threshold)[0]
                similar_keywords = [keywords_list[idx] for idx in similar_indices]
                
                # 选择最短的关键词作为组名
                group_name = min(similar_keywords, key=len)
                concept_groups[group_name] = similar_keywords
                
                # 标记已处理
                used_indices.update(similar_indices)
            
            return concept_groups
            
        except Exception as e:
            print(f"相似度计算错误: {e}")
            # 如果向量化失败，返回原始关键词
            return {kw: [kw] for kw in keywords_list}
    
    def replace_with_concept_groups(self, df, de_column='kw', concept_groups: Dict[str, List[str]] = None):
        """用概念组替换DE列"""
        if concept_groups is None:
            concept_groups = self.concept_groups
        
        # 创建反向映射：关键词 -> 概念组名
        reverse_mapping = {}
        for group_name, keywords in concept_groups.items():
            for keyword in keywords:
                reverse_mapping[keyword] = group_name
        
        def replace_keywords(text):
            if pd.isna(text):
                return ""
            
            text_str = str(text)
            keywords = text_str.split(';')
            replaced_keywords = []
            
            for keyword in keywords:
                clean_keyword = keyword.strip().lower()
                if clean_keyword in reverse_mapping:
                    replaced_keywords.append(reverse_mapping[clean_keyword])
                else:
                    replaced_keywords.append(clean_keyword)  # 保持原样
            
            return '; '.join(replaced_keywords)
        
        df_cleaned = df.copy()
        df_cleaned[de_column] = df_cleaned[de_column].apply(replace_keywords)
        
        return df_cleaned
    
    def clean_dataframe(self, df, de_column='kw', ab_column='AB', similarity_threshold: float = 0.8, save_new_abbreviations: bool = True):
        """完整的清洗流程"""
        # 新增步骤：预处理空的DE字段
        
        print("开始第一步：关键词分裂和清洗...")
        cleaned_keywords_list = self.step1_split_and_clean(df, de_column)
        
        print("开始第二步：缩写扩展和小写化...")
        # 收集所有关键词
        all_keywords = set()
        for keywords in cleaned_keywords_list:
            all_keywords.update(keywords)
        
        processed_keywords_set = self.step2_abbreviation_expansion(all_keywords)
        print(f"处理后关键词数量: {len(processed_keywords_set)}")
        
        # 保存新发现的缩写词
        if save_new_abbreviations and self.new_abbreviations:
            print(f"发现 {len(self.new_abbreviations)} 个新缩写词，正在保存到缩写词表...")
            self._save_new_abbreviations()
        
        print("开始第三步：相似度聚类...")
        self.concept_groups = self.step3_similarity_clustering(processed_keywords_set, similarity_threshold)
        print(f"生成概念组数量: {len(self.concept_groups)}")
        
        print("开始替换DE列...")
        df_cleaned = self.replace_with_concept_groups(df, de_column, self.concept_groups)
        
        return df_cleaned, self.concept_groups    
   
    
def dataframe_to_citespace_txt(df, output_file, id_column=None):
    """
    将DataFrame转换为CiteSpace可识别的纯文本格式
    
    Parameters:
    df: pandas DataFrame, 包含文献数据的DataFrame
    output_file: str, 输出文件路径
    id_column: str, 用于标识每条记录的唯一ID列（可选）
    """
    
    # 定义CiteSpace字段映射（根据您的DataFrame列名调整）
    field_mapping = {
        'FN': 'FN',  # 文件头
        'VR': 'VR',  # 版本号
        'PT': 'PT',  # 出版物类型
        'AU': 'AU',  # 作者
        'AF': 'AF',  # 作者全称
        'TI': 'TI',  # 标题
        'SO': 'SO',  # 来源
        'LA': 'LA',  # 语言
        'DT': 'DT',  # 文档类型
        'kw_v2': 'DE',  # 关键词
        'ID': 'ID',  # 标识符
        'AB': 'AB',  # 摘要
        'C1': 'C1',  # 作者地址
        'C3': 'C3',  # 机构
        'RP': 'RP',  # 通讯作者
        'EM': 'EM',  # 邮箱
        'RI': 'RI',  # 研究者ID
        'OI': 'OI',  # ORCID ID
        'FU': 'FU',  # 基金
        'FX': 'FX',  # 基金说明
        'CR': 'CR',  # 参考文献
        'NR': 'NR',  # 参考文献数
        'TC': 'TC',  # 被引频次
        'Z9': 'Z9',  # 总被引频次
        'U1': 'U1',  # 使用次数1
        'U2': 'U2',  # 使用次数2
        'PU': 'PU',  # 出版商
        'PI': 'PI',  # 出版地
        'PA': 'PA',  # 出版商地址
        'SN': 'SN',  # ISSN
        'EI': 'EI',  # EISSN
        'J9': 'J9',  # 期刊缩写
        'JI': 'JI',  # ISO期刊缩写
        'PD': 'PD',  # 出版日期
        'PY': 'PY',  # 出版年
        'VL': 'VL',  # 卷
        'IS': 'IS',  # 期
        'BP': 'BP',  # 起始页
        'EP': 'EP',  # 结束页
        'DI': 'DI',  # DOI
        'EA': 'EA',  # 提前访问日期
        'PG': 'PG',  # 页数
        'WC': 'WC',  # Web of Science分类
        'WE': 'WE',  # Web of Science扩展
        'SC': 'SC',  # 研究领域
        'GA': 'GA',  # 文献传递号
        'UT': 'UT',  # 入藏号
        'ER': 'ER',  # 记录结束
        'EF': 'EF'   # 文件结束
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        # 处理每条记录
        for idx, row in df.iterrows():
            record_id = row[id_column] if id_column else idx + 1
            
            # 写入记录开始标记
            f.write(f'FN Clarivate Analytics Web of Science\n')
            f.write(f'VR 1.0\n')
            
            # 遍历所有可能的字段
            for field, label in field_mapping.items():
                if field in ['FN', 'VR', 'ER', 'EF']:
                    continue  # 这些字段已单独处理
                    
                if field in row and pd.notna(row[field]):
                    value = str(row[field])
                    
                    # 处理多行字段（如作者、关键词等）
                    if field in ['AU', 'AF', 'CR', 'C1', 'FU']:
                        # 按分号或逗号分割多项内容
                        if ';' in value:
                            items = [item.strip() for item in value.split(';') if item.strip()]
                        elif ',' in value:
                            items = [item.strip() for item in value.split(',') if item.strip()]
                        else:
                            items = [value]
                        
                        # 写入多行格式
                        if len(items) > 1:
                            f.write(f'{label} {items[0]}\n')
                            for item in items[1:]:
                                f.write(f'   {item}\n')
                        else:
                            f.write(f'{label} {value}\n')
                    
                    else:
                        # 处理长文本自动换行（如标题、摘要）
                        if len(value) > 80 and field in ['TI', 'AB']:
                            f.write(f'{label} {value[:80]}\n')
                            # 剩余文本每行缩进3个空格
                            for i in range(80, len(value), 80):
                                f.write(f'   {value[i:i+80]}\n')
                        else:
                            f.write(f'{label} {value}\n')
            
            # 写入记录结束标记
            f.write('ER\n\n')
        
        # 写入文件结束标记
        f.write('EF\n')
        
        
        
# 使用示例
if __name__ == "__main__":
    # 创建示例数据
    abbreviation_file = "D:/research/2025/LLM赋能KG/文献数据/wos/citespace/input/缩写词表.xlsx" 
    df = pd.read_excel("D:/research/2025/LLM赋能KG/文献数据/wos/数据清洗/wos_origin_去重后20260121.xlsx")
    print("原始数据:")
    print(df)
    print("\n" + "="*50 + "\n")
    

    df["ab_only_df"],df["de_only_df"], df["all_k"]  = compare_keyword_columns(df)
    
    print("\n" + "="*50 + "\n")
    df.to_excel("D:/research/2025/LLM赋能KG/文献数据/wos/数据清洗/wos_origin_去重后20260121_ab_compare.xlsx", index=False)

#    df_s = pd.read_excel("D:/research/2025/LLM赋能KG/文献数据/wos/数据清洗/wos_origin_去重后20260121_ab_compare.xlsx")
    generator = KeywordGenerator()
    
    df_kw_v2 = generator.preprocess_keyword(df,'AB-摘要','all_k')
        
    df_kw_v2.to_excel("D:/research/2025/LLM赋能KG/文献数据/wos/citespace/input/wos_origin_20260127_kwfromab_v2.xlsx", index=False)
    
    df_kw_v2 = pd.read_excel("D:/research/2025/LLM赋能KG/文献数据/wos/citespace/input/wos_origin_20260127_kwfromab_v2.xlsx")
    cleaner = KeywordCleaner(abbreviation_file_path=abbreviation_file)
    # 执行清洗（现在会自动处理空的DE字段）
    df_kw_v2_cleaned, df_kw_v2_concept_groups = cleaner.clean_dataframe(df_kw_v2, de_column = "kw_v2",similarity_threshold=0.9, save_new_abbreviations=True)
    
    # 创建词形还原器实例
    lemmatizer = KeywordLemmatizer()
    
    # 高级词形还原处理（移除停用词和标点）
    df_kw_v2_advanced = lemmatizer.advanced_lemmatization(
        df_kw_v2_cleaned, 
        de_column='kw_v2',
        remove_stopwords=False, 
        remove_punctuation=True,
        min_word_length=1
    )
    print("\n高级词形还原处理后:")
    print(df_kw_v2_advanced)
    
    
#    a = df_advanced[df_advanced['UT'] == 'WOS:001133994200001']['DE']
#    df_advanced[df_advanced["TI"] == "A Concise Relation Extraction Method Based on the Fusion of Sequential and Structural Features Using ERNIE"]["DE"]
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace(r'\bqa\b', 'question answer', regex=True)
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace(r"\bai\b","artificial intelligence", regex=True)
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace(r"\brag\b","retrieval augmented generation", regex=True)
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace(r"\bllm\b","large language model", regex=True)
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace(r"\bkg\b","knowledge graph", regex=True)
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace(r"\bbert\b","bidirectional encoder representations from transformers", regex=True)
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace(r"\bnlp\b","natural language process", regex=True)
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace(r"\bkgqa\b","knowledge graph question answer", regex=True)
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace(r"\bgraphqa\b","graph question answer", regex=True)
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace(r"\bcrf\b","conditional random field", regex=True)
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace(r"\bner\b","name entity recognition", regex=True)
    
    
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("large language model large language model","large language model")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("large large language model","large language model")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("pre training","pretrained")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("pretraining","pretrained")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("pre trained","pretrained")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("pre train","pretrained")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("datum","data")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("multi agent","multiagent")
    #df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("multi model","multimodel")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("multi modal","multimodal")
    #df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("multimodal","multimodel")
    #df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("multimodel","multimodal")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("large scale language model","large language model")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("large model","large language model")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("natural language processing","natural language process")

    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("relationship extraction","relation extraction")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("efficient question answer","question answer")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("question answer system","question answer")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("question answer task","question answer")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("entity recognition","name entity recognition")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("name name entity recognition","name entity recognition")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("name name entity recognition name entity recognition","name entity recognition")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("name name entity recognition(ner","name entity recognition")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("knowledge graph completion kgc","knowledge graph completion")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("knowledge graph completion task","knowledge graph completion")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("knowledge graph embed kge","knowledge graph embed")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("knowledge graph question answer knowledge graph question answer","knowledge graph question answer")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("knowledge graph reasoning kgr","knowledge graph reasoning")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("knowledge graph reasoning task","knowledge graph reasoning")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("pretrained model","pretrained language model")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("retrieval augment generation rag","retrieval augmented generation")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("retrieval augment generation","retrieval augmented generation")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("retrieval augmented generation system","retrieval augmented generation")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("retrieval augmented generation technique","retrieval augmented generation")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("retrieval augmented generation approach","retrieval augmented generation")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("retrieval augmented generation framework","retrieval augmented generation")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("retrieval augmented generation retrieval augmented generation","retrieval augmented generation")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("generative retrieval augment","retrieval augmented generation")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("retrieval augmented generation rag","retrieval augmented generation")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("artificial intelligence task", "artificial intelligence")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("automate kg construction", "automate knowledge graph construction")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("automate construction", "automate knowledge graph construction")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("automatic construction", "automate knowledge graph construction")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("complete knowledge graph", "knowledge graph completion")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("knowledge graph completion ability", "knowledge graph completion")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("knowledge graph completion model", "knowledge graph completion")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("knowledge question answer", "knowledge graph question answer")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("knowledge graph question answer dataset", "knowledge graph question answer")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("knowledge graph drive question answer", "knowledge graph question answer")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("q&a", "question answer")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("link forecasting", "link prediction")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("link prediction task", "link prediction")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("link prediction technique", "link prediction")


    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("automate knowledge construction","automate knowledge graph construction")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("autokg","automate knowledge graph construction")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("knowledge graph automation","automate knowledge graph construction")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("multi agent","multiagent")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("multi hop","multihop")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("multichain","multi chain")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("multichoice","multi choice")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("multidomain","multi domain")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("neo4j graph database","neo4j")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("ontological knowledge","ontological knowledge graph")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("ontological knowledge graph graph","ontological knowledge graph")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("abstract meaning representation amr","abstract meaning representation")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("commonsenseqa","commonsense question answer")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("knowledge graphqa","knowledge graph question answer")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("rdf triple","rdf")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("knowledge completion","knowledge graph completion")

    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace(r"\bdomain knowledge\b","domain specific knowledge", regex=True)
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("high quality domain specific knowledge graph","domain specific knowledge graph")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("domain specific graph","domain specific knowledge graph")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("domain specific knowledge graph construction","domain specific knowledge graph")

    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("q a","question answer")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("link prediction","relation prediction")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("entity link","entity relationship")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("entity relation extraction","relation extraction")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("relation entity joint extraction","joint extraction of entity relationship")

    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("entity relation extraction","relation extraction")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("relation entity joint extraction","joint extraction of entity relationship")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("clinical decision make","clinical decision support")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace("relation entity joint extraction","joint extraction of entity relationship")
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace(r"\bknowledge embe\b","knowledge embed", regex=True)
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace(r"\bpretrained large language model\b","pretrained language model", regex=True)
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace(r"\bknowledge graph augment large language model\b","knowledge graph enhance large language model", regex=True)
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace(r"\bpretraine large language model\b","pretrained language model", regex=True)
    df_kw_v2_advanced['kw_v2'] = df_kw_v2_advanced['kw_v2'].str.replace(r"\bpretraine language model\b","pretrained language model", regex=True)



    df_kw_v2_advanced["v1_only_df"],df_kw_v2_advanced["v2_only_df"], df_kw_v2_advanced["all_k"]  = compare_keyword_columns(df_kw_v2_advanced,ab_col = "kw_from_ab",de_col = "kw_v2")
    df_kw_v2_advanced.to_excel("D:/research/2025/LLM赋能KG/文献数据/wos/数据清洗/wos_origin_20260127_kwfromab_v2_clean.xlsx", index=False)
    
#    df_kw_v2_advanced =  pd.read_excel("D:/research/2025/LLM赋能KG/文献数据/wos/数据清洗/wos_origin_20260127_kwfromab_v2_clean.xlsx")
    # 转换为CiteSpace格式
    dataframe_to_citespace_txt(df_kw_v2_advanced, 'D:/research/2025/LLM赋能KG/文献数据/wos/citespace/input/wos_origin_20260203.txt')
    
    print("DataFrame已成功转换为CiteSpace格式文件: wos_origin_20260203.txt")