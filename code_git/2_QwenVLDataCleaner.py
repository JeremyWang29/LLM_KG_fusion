import pandas as pd
import re
import json
from typing import List, Dict, Tuple, Optional
import requests
from openai import OpenAI
import ast
import itertools
import openpyxl
from openpyxl import load_workbook
from openpyxl.drawing.image import Image
import base64
import io
import os
from PIL import Image as PILImage
from nameparser import HumanName
import concurrent.futures
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import time
from queue import Queue
import traceback

class QwenVLDataCleaner:
    def __init__(self, excel_path, api_key="sk-51f12b12f28d44ef8a95cc6d30ebbea3", 
                 image_model_type="qwen3-vl-plus", text_model_type="qwen-plus",
                 max_workers=5, timeout=30):
        """
        初始化Qwen3-VL-Plus数据清洗器
        """
        self.excel_path = excel_path
        self.api_key = api_key
        self.image_model_type = image_model_type
        self.text_model_type = text_model_type
        self.max_workers = max_workers
        self.timeout = timeout
        self.base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        
        # 初始化OpenAI客户端（兼容Qwen3-VL-Plus API）
        # 创建线程安全的客户端列表
        self.client_pool = Queue()
        for _ in range(max_workers):
            self.client_pool.put(OpenAI(
                api_key=api_key,
                base_url=self.base_url
            ))
        
        # 线程锁用于保护客户端获取和释放
        self.client_lock = threading.Lock()
        
    def get_client(self):
        """获取一个客户端实例（线程安全）"""
        with self.client_lock:
            if not self.client_pool.empty():
                return self.client_pool.get()
            else:
                # 如果池中无可用客户端，创建新的
                return OpenAI(api_key=self.api_key, base_url=self.base_url)
    
    def return_client(self, client):
        """返回客户端到池中（线程安全）"""
        with self.client_lock:
            self.client_pool.put(client)
    
    def extract_images_from_excel(self, excel_path):
        """
        从Excel中提取图片并获取二进制数据及Base64编码
        """
        # 加载工作簿
        wb = load_workbook(excel_path)
        ws = wb.active
        
        results = []
        
        # 遍历工作表中的所有图片
        for i, img in enumerate(ws._images):
            try:
                # 获取图片的二进制数据
                image_binary = img._data()
                
                # 进行Base64编码
                image_base64 = base64.b64encode(image_binary).decode('utf-8')
                
                # 获取图片位置信息
                cell_ref = "未知位置"
                UT = None
                if hasattr(img, 'anchor') and hasattr(img.anchor, '_from'):
                    col = img.anchor._from.col + 1
                    row = img.anchor._from.row + 1
                    cell_ref = f"行{row}, 列{col}"
                    # 获取对应行的UT值（假设UT在第62列）
                    UT = ws.cell(row, 62).value if ws.cell(row, 62).value else f"UT_{row}"
                
                results.append({
                    'UT': UT,
                    'image_index': i,
                    'binary_data': image_binary,
                    'base64_data': image_base64,
                    'cell_reference': cell_ref,
                    'data_size': len(image_binary)
                })
                
                print(f"图片{i+1} - 位置: {cell_ref}, 大小: {len(image_binary)}字节")
                
            except Exception as e:
                print(f"处理图片{i}时出错: {e}")
        
        return pd.DataFrame(results)
    
    def check_api_health(self) -> bool:
        """
        检查Qwen3-VL-Plus API的健康状态
        """
        try:
            # 使用简单的文本提示进行健康检查[1](@ref)
            messages = [{
                "role": "user", 
                "content": [{"type": "text", "text": "回复'ok'"}]
            }]
            
            client = self.get_client()
            try:
                response1 = client.chat.completions.create(
                    model=self.text_model_type,
                    messages=messages,
                    max_tokens=10,
                    temperature=0.1
                )
                response2 = client.chat.completions.create(
                    model=self.image_model_type,
                    messages=messages,
                    max_tokens=10,
                    temperature=0.1
                )
                
                if response1.choices[0].message.content.lower() == "ok" and response2.choices[0].message.content.lower() == "ok":
                    return "ok"
                else:
                    return False
            finally:
                self.return_client(client)
                
        except Exception as e:
            print(f"API健康检查失败: {e}")
            return False
    
    def extract_entities_text(self, text: str, content_type="text", client=None) -> Dict:
        """
        使用tQWEN从文本/图像中抽取实体（姓名和机构）
        """
        if client is None:
            client = self.get_client()
            return_client = True
        else:
            return_client = False
            
        try:
            # 构建正确的消息格式[1,2](@ref)
            messages = [
                {
                    "role": "system", 
                    "content": "你是一个专业的信息抽取助手，专门从文本中提取人物姓名和机构名称，并以标准JSON格式返回结果。"
                },
                {
                    "role": "user",
                    "content": f"""请从以下文本中精确抽取所有人物姓名和对应的机构/组织名称：
文本："{text}"

要求：
1. 识别所有出现的人物姓名，姓在前，名在后
2. 识别所有提到的机构、公司、组织名称，并将其缩写补充完整
3. 建立姓名与机构的对应关系
4. 以标准JSON格式返回结果，确保JSON语法正确

返回格式示例：
{{
    "persons": ["Yifu Gao", "Dai, Xinbang", "Bai, Huan", "Zhong Zhao"],
    "organizations": ["Xinjiang Univ, Coll Informat Sci & Engn, Urumqi 830049, Peoples R China", "Univ Macerata, Dept Humanities, Macerata, Italy", "Oak Ridge National Lab", "Jiangxi Agr Univ"],
    "relationships": [
        {{"person": "Gao, Yifu", "organization": "Xinjiang University"}},
        {{"person": "Dai, Xinbang", "organization": "University Macerata"}},
        {{"person": "Bai, Huan", "organization": "Oak Ridge National Laboratory"}},
        {{"person": "Zhao, Zhong", "organization": "Jiangxi Agricultural University"}}
    ]
}}

请确保只返回纯JSON格式，不要包含任何解释性文本。"""
                }
            ]
            
            # 使用正确的API调用方式[4](@ref)
            response = client.chat.completions.create(
                model=self.text_model_type,
                messages=messages,
                extra_body={"enable_thinking":True},
                temperature=0.1,
                timeout=300
            )
            
            extracted_text = response.choices[0].message.content
            
            # 增强的JSON解析逻辑[3](@ref)
            try:
                # 尝试直接解析
                return json.loads(extracted_text)
            except json.JSONDecodeError:
                # 如果直接解析失败，尝试提取JSON部分
                json_match = re.search(r'\{.*\}', extracted_text, re.DOTALL)
                if json_match:
                    return json.loads(json_match.group())
                else:
                    print(f"无法从响应中提取JSON: {extracted_text}")
                    return {"raw_output": extracted_text}
                    
        except Exception as e:
            print(f"实体抽取错误: {e}")
            return {"error": str(e)}
        finally:
            if return_client and client:
                self.return_client(client)
                
    def extract_entities_image(self, content_data, content_type="image", client=None) -> Dict:
        """
        使用Qwen3-VL-Plus从文本/图像中抽取实体（姓名和机构）
        """
        if client is None:
            client = self.get_client()
            return_client = True
        else:
            return_client = False
            
        try:
            # 构建消息内容 - 使用OpenAI兼容格式[1](@ref)
            messages = []
            
            # 添加系统提示词
            system_prompt = """你是一个专业的信息抽取助手，专门从图片中提取人物姓名和机构名称，并以标准JSON格式返回结果。
            
要求：
1. 识别所有出现的人物姓名，姓在前，名在后
2. 识别所有提到的机构、公司、组织名称，并将其缩写、简写补充完整
3. 建立姓名与机构的对应关系
4. 以JSON格式返回结果

返回格式示例：
{{
    "persons": ["Yifu Gao", "Dai, Xinbang", "Bai, Huan", "Zhong Zhao"],
    "organizations": ["Xinjiang Univ, Coll Informat Sci & Engn, Urumqi 830049, Peoples R China", "Univ Macerata, Dept Humanities, Macerata, Italy", "Oak Ridge National Lab", "Jiangxi Agr Univ"],
    "relationships": [
        {{"person": "Gao, Yifu", "organization": "Xinjiang University"}},
        {{"person": "Dai, Xinbang", "organization": "University MacerataUniversity of Illinois Urbana-Champaign"}},
        {{"person": "Bai, Huan", "organization": "Oak Ridge National Laboratory"}},
        {{"person": "Zhao, Zhong", "organization": "Jiangxi Agricultural University"}}
    ]
}}
请确保只返回纯JSON格式，不要包含任何解释性文本。"""
            
            messages.append({"role": "system", "content": system_prompt})
            
            # 构建用户消息内容
            user_content = []
            
            if content_type == "image" and content_data:
                # 添加图片内容 - 使用Base64格式[1](@ref)
                user_content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{content_data}"
                    }
                })
            
            # 添加文本提示
            extraction_prompt = "请从以上内容中精确抽取所有人物姓名和对应的机构/组织名称，并以标准JSON格式返回。"
            user_content.append({"type": "text", "text": extraction_prompt})
            
            messages.append({
                "role": "user",
                "content": user_content
            })
            
            # 调用Qwen3-VL-Plus API[1](@ref)
            response = client.chat.completions.create(
                model=self.image_model_type,
                messages=messages,
                extra_body={
                    'enable_thinking': True,
                    "thinking_budget": 81920},
                temperature=0.1,
                max_tokens=2048
            )
            
            extracted_text = response.choices[0].message.content
            
            # 增强的JSON解析逻辑
            try:
                # 尝试提取JSON部分
                json_match = re.search(r'\{[\s\S]*\}', extracted_text)
                if json_match:
                    return json.loads(json_match.group())
                else:
                    # 如果正则匹配失败，尝试直接解析
                    return json.loads(extracted_text)
            except json.JSONDecodeError as e:
                print(f"JSON解析错误: {e}")
                print(f"原始响应: {extracted_text}")
                # 返回错误信息但结构完整的JSON
                return {
                    "persons": [],
                    "organizations": [],
                    "relationships": [],
                    "error": f"JSON解析失败: {str(e)}",
                    "raw_output": extracted_text[:500]
                }
                    
        except Exception as e:
            error_msg = f"实体抽取错误: {e}"
            print(error_msg)
            return {"error": error_msg}
        finally:
            if return_client and client:
                self.return_client(client)
    
    def _process_single_row(self, row_data):
        """处理单行数据（线程函数）"""
        try:
            idx, row, text_column = row_data
            
            # 获取C1列的内容
            c1_content = str(row[text_column]) if pd.notna(row[text_column]) else ""
            base64_data = row['base64_data'] if 'base64_data' in row and pd.notna(row['base64_data']) else None
            
            # 判断内容类型
            if base64_data:
                # 处理图片内容
                content_type = "image"
                display_content = f"图片数据({len(base64_data)}字符)"
                # 为线程获取客户端
                client = self.get_client()
                try:
                    entities = self.extract_entities_image(base64_data, "image", client)
                finally:
                    self.return_client(client)
            elif c1_content and c1_content != "nan":
                # 处理文本内容
                content_type = "text"
                display_content = c1_content[:100] + "..." if len(c1_content) > 100 else c1_content
                # 为线程获取客户端
                client = self.get_client()
                try:
                    entities = self.extract_entities_text(c1_content, "text", client)
                finally:
                    self.return_client(client)
            else:
                # 空内容
                return {
                    "idx": idx,
                    "UT": row.get('UT', ''),
                    "original_content": "",
                    "persons": [],
                    "organizations": [], 
                    "relationships": [],
                    "content_type": "empty"
                }
            
            # 整理结果
            result = {
                "idx": idx,
                "UT": row.get('UT', ''),
                "original_content": display_content,
                "persons": entities.get("persons", []),
                "organizations": entities.get("organizations", []),
                "relationships": entities.get("relationships", []),
                "content_type": content_type,
                "error": entities.get("error", "")
            }
            
            return result
            
        except Exception as e:
            print(f"处理第 {row_data[0]} 行时出错: {e}")
            return {
                "idx": row_data[0],
                "UT": row_data[1].get('UT', ''),
                "original_content": f"错误: {str(e)[:100]}",
                "persons": [],
                "organizations": [],
                "relationships": [],
                "content_type": "error",
                "error": str(e)
            }
    
    def clean_dataframe(self, df: pd.DataFrame, text_column: str = "C1") -> pd.DataFrame:
        """
        对DataFrame进行数据清洗和实体抽取，处理C1列的文本及图片混合数据（多线程版）
        """
        # 提取Excel中的图片
        df_image = self.extract_images_from_excel(self.excel_path)
        
        # 合并数据
        if not df_image.empty and 'UT' in df_image.columns and 'UT' in df.columns:
            df_all = pd.merge(df, df_image, on="UT", how="left")
        else:
            df_all = df.copy()
            df_all['base64_data'] = None
        
        print(f"开始处理 {len(df_all)} 行数据，文本列: {text_column}...")
        print(f"使用 {self.max_workers} 个线程并行处理")
        
        results = []
        processed_count = 0
        start_time = time.time()
        
        # 准备数据用于多线程处理
        row_data_list = [(i, row, text_column) for i, (_, row) in enumerate(df_all.iterrows())]
        
        # 使用ThreadPoolExecutor进行多线程处理
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # 提交所有任务
            future_to_row = {executor.submit(self._process_single_row, row_data): row_data for row_data in row_data_list}
            
            # 处理完成的任务
            for future in as_completed(future_to_row):
                row_data = future_to_row[future]
                try:
                    result = future.result(timeout=self.timeout)
                    results.append(result)
                    processed_count += 1
                    
                    # 打印进度
                    if processed_count % 5 == 0 or processed_count == len(df_all):
                        elapsed_time = time.time() - start_time
                        speed = processed_count / elapsed_time if elapsed_time > 0 else 0
                        eta = (len(df_all) - processed_count) / speed if speed > 0 else 0
                        print(f"进度: {processed_count}/{len(df_all)} ({(processed_count/len(df_all))*100:.1f}%) | "
                              f"速度: {speed:.1f} 行/秒 | ETA: {eta/60:.1f} 分钟")
                        
                except Exception as e:
                    print(f"处理任务时出错: {e}")
                    # 添加错误结果
                    results.append({
                        "idx": row_data[0],
                        "UT": row_data[1].get('UT', ''),
                        "original_content": f"任务执行错误: {str(e)[:100]}",
                        "persons": [],
                        "organizations": [],
                        "relationships": [],
                        "content_type": "error",
                        "error": str(e)
                    })
        
        # 按原始顺序排序结果
        results.sort(key=lambda x: x['idx'])
        
        # 计算总时间
        total_time = time.time() - start_time
        print(f"处理完成！总用时: {total_time:.1f}秒，平均速度: {len(df_all)/total_time:.1f} 行/秒")
        
        # 将结果转换为DataFrame
        result_df = pd.DataFrame(results)
        
        # 合并原始数据和抽取结果
        if 'UT' in df.columns and 'UT' in result_df.columns:
            final_df = pd.merge(df, result_df.drop(columns=['idx']), on="UT", how="left")
        else:
            final_df = pd.concat([df.reset_index(drop=True), 
                                 result_df.drop(columns=['idx']).reset_index(drop=True)], 
                               axis=1)
        
        return final_df
    
    def simple_expansion(self, df, relationship_col="relationships"):
        """
        展开作者与单位的关系
        """
        try:
            # 确保关系列是字符串格式
            df[relationship_col] = df[relationship_col].astype(str)
            
            # 展开列表并重置索引
            df_expanded = df.explode(relationship_col).reset_index(drop=True)
            
            # 过滤掉空值
            df_expanded = df_expanded[df_expanded[relationship_col] != "[]"]
            df_expanded = df_expanded[df_expanded[relationship_col] != "nan"]
            
            if len(df_expanded) == 0:
                return df
            
            # 将字符串转换为字典
            relationships_series = df_expanded[relationship_col].apply(
                lambda x: ast.literal_eval(x) if isinstance(x, str) and x.startswith('{') else {}
            )
            
            # 将字典转换为列
            relationships_df = pd.json_normalize(relationships_series)
            
            if not relationships_df.empty:
                # 合并结果
                result_df = pd.concat([
                    df_expanded.drop(columns=[relationship_col]).reset_index(drop=True),
                    relationships_df.reset_index(drop=True)
                ], axis=1)
                
                return result_df.rename(columns={
                    'person': 'person_name',
                    'organization': 'organization_name'
                })
            else:
                return df
                
        except Exception as e:
            print(f"关系展开错误: {e}")
            return df
    
    def generate_coauthor_pairs(self, authors_json_str):
        """
        将JSON字符串解析，并生成所有可能的两人合作对列表
        """
        
        try:
            # 安全解析JSON字符串
            if isinstance(authors_json_str, str):
                authors_list = ast.literal_eval(authors_json_str)
                
            else:
                authors_list = authors_json_str
            
            if not isinstance(authors_list, list):
                return []
            
            # 生成所有可能的两人组合
            pairs = []
            for author1, author2 in itertools.combinations(authors_list, 2):
                # 确保每个作者都有必要的字段
                if (isinstance(author1, dict) and isinstance(author2, dict) and
                    'person' in author1 and 'person' in author2):
                    
                    pair_dict = {
                        'person1': author1.get('person', ''),
                        'organization1': author1.get('organization', ''),
                        'person2': author2.get('person', ''),
                        'organization2': author2.get('organization', '')
                    }
                    pairs.append(pair_dict)
            
            return pairs
            
        except Exception as e:
            print(f"生成合作对错误: {e}")
            return []


class NameFormatter:
    """
    姓名格式化类，用于将作者姓名统一规范为"姓, 名"的格式
    """
    
    def __init__(self, auto_detect_format: bool = True):
        """
        初始化姓名格式化器
        
        参数:
            auto_detect_format: 是否自动检测姓名格式
        """
        self.auto_detect_format = auto_detect_format
        self.processed_count = 0
        
    def format_single_name(self, name: str) -> str:
        """
        将单个姓名格式化为"姓, 名"的格式[1](@ref)
        
        参数:
            name: 原始姓名字符串
            
        返回:
            str: 格式化后的姓名
        """
        if pd.isna(name) or name == '':
            return name
        
        # 去除多余空格
        name = str(name).strip()
        
        # 如果已经是"姓, 名"格式，直接返回[3](@ref)
        if ',' in name and name.count(',') == 1:
            parts = name.split(',')
            last_name = parts[0].strip()
            first_name = parts[1].strip()
            return f"{last_name}, {first_name}"
        
        try:
            # 使用nameparser库解析姓名[1](@ref)
            parsed_name = HumanName(name)
            
            # 提取姓和名
            last_name = parsed_name.last
            first_name = f"{parsed_name.first} {parsed_name.middle}".strip()
            
            # 如果名称为空，尝试其他解析方法[4,5](@ref)
            if not last_name:
                # 使用空格分割的简单方法
                name_parts = name.split()
                if len(name_parts) >= 2:
                    last_name = name_parts[-1]  # 最后一个部分作为姓
                    first_name = ' '.join(name_parts[:-1])  # 前面部分作为名
                else:
                    return name  # 无法解析，返回原名称
            
            # 格式化输出[2](@ref)
            if first_name:
                formatted_name = f"{last_name}, {first_name}"
            else:
                formatted_name = last_name
                
            self.processed_count += 1
            return formatted_name
            
        except Exception as e:
            print(f"解析姓名 '{name}' 时出错: {e}")
            return name
    
    def format_name_list(self, name_list: List[str]) -> List[str]:
        """
        处理姓名列表，返回格式化后的列表
        
        参数:
            name_list: 原始姓名列表
            
        返回:
            List[str]: 格式化后的姓名列表
        """
        return [self.format_single_name(name) for name in name_list if pd.notna(name)]
    
    def format_dataframe(self, df: pd.DataFrame, name_columns: List[str] = None) -> pd.DataFrame:
        """
        对DataFrame中的姓名列进行格式化处理[1](@ref)
        
        参数:
            df: 包含姓名列的DataFrame
            name_columns: 需要处理的姓名列名列表，默认为['person1', 'person2']
            
        返回:
            pd.DataFrame: 处理后的DataFrame
        """
        if name_columns is None:
            name_columns = ['person1', 'person2']
        
        # 创建副本以避免修改原始数据
        result_df = df.copy()
        
        # 重置处理计数器
        self.processed_count = 0
        
        for col in name_columns:
            if col in result_df.columns:
                result_df[col] = result_df[col].apply(
                    lambda x: self.format_single_name(x) if pd.notna(x) else x
                )
        
        print(f"成功处理了 {self.processed_count} 个姓名")
        return result_df
    
    def detect_name_format(self, name: str) -> Dict[str, str]:
        """
        检测姓名的格式类型[3](@ref)
        
        参数:
            name: 姓名字符串
            
        返回:
            Dict: 包含格式检测结果的字典
        """
        if pd.isna(name) or name == '':
            return {"format": "empty", "parts": 0}
        
        name = str(name).strip()
        
        # 检测格式
        if ',' in name:
            parts = name.split(',')
            if len(parts) == 2:
                return {
                    "format": "last_first", 
                    "parts": 2,
                    "last_name": parts[0].strip(),
                    "first_name": parts[1].strip()
                }
        
        name_parts = name.split()
        if len(name_parts) == 1:
            return {"format": "single", "parts": 1, "name": name_parts[0]}
        elif len(name_parts) == 2:
            return {
                "format": "first_last", 
                "parts": 2,
                "first_name": name_parts[0],
                "last_name": name_parts[1]
            }
        else:
            return {
                "format": "complex", 
                "parts": len(name_parts),
                "first_name": ' '.join(name_parts[:-1]),
                "last_name": name_parts[-1]
            }
    
    def batch_detect_formats(self, names: List[str]) -> pd.DataFrame:
        """
        批量检测姓名格式
        
        参数:
            names: 姓名列表
            
        返回:
            pd.DataFrame: 格式检测结果
        """
        results = []
        for name in names:
            if pd.notna(name):
                format_info = self.detect_name_format(name)
                format_info['original_name'] = name
                results.append(format_info)
        
        return pd.DataFrame(results)
    
    def get_statistics(self, df: pd.DataFrame, name_columns: List[str]) -> Dict:
        """
        获取姓名格式化的统计信息
        
        参数:
            df: 包含姓名列的DataFrame
            name_columns: 姓名列名列表
            
        返回:
            Dict: 统计信息字典
        """
        stats = {
            "total_names": 0,
            "formatted_names": 0,
            "different_formats": {},
            "name_columns": name_columns
        }
        
        for col in name_columns:
            if col in df.columns:
                col_stats = self._analyze_column(df[col])
                stats["total_names"] += col_stats["total"]
                stats["formatted_names"] += col_stats["formatted"]
                stats["different_formats"].update(col_stats["formats"])
        
        return stats
    
    def _analyze_column(self, series: pd.Series) -> Dict:
        """
        分析单个列的姓名格式情况
        """
        total = series.count()
        formatted = 0
        formats = {}
        
        for name in series:
            if pd.notna(name):
                format_info = self.detect_name_format(name)
                format_type = format_info["format"]
                formats[format_type] = formats.get(format_type, 0) + 1
                
                if format_type == "last_first":
                    formatted += 1
        
        return {
            "total": total,
            "formatted": formatted,
            "formats": formats
        }


class AuthorPairProcessor:
    """
    作者合作对处理器，专门处理包含UT、person1、organization1、person2、organization2的数据[1](@ref)
    """
    
    def __init__(self):
        """初始化作者合作对处理器"""
        self.name_formatter = NameFormatter()
        
    def process_author_pairs(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        处理作者合作对数据框中的姓名格式
        
        参数:
            df: 包含UT、person1、organization1、person2、organization2列的DataFrame
            
        返回:
            pd.DataFrame: 处理后的DataFrame
        """
        required_columns = ['UT', 'person1', 'organization1', 'person2', 'organization2']
        
        # 检查必要列是否存在
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"缺少必要列: {missing_columns}")
        
        print("开始处理作者合作对姓名格式...")
        
        # 格式化姓名列
        result_df = self.name_formatter.format_dataframe(df, ['person1', 'person2'])
        
        # 获取统计信息
        stats = self.name_formatter.get_statistics(result_df, ['person1', 'person2'])
        self._print_statistics(stats)
        
        return result_df
    
    def _print_statistics(self, stats: Dict):
        """打印统计信息"""
        print(f"\n=== 姓名格式化统计 ===")
        print(f"总姓名数: {stats['total_names']}")
        print(f"已格式化数: {stats['formatted_names']}")
        print(f"格式化率: {stats['formatted_names']/stats['total_names']*100:.1f}%")
        print("格式分布:")
        for format_type, count in stats['different_formats'].items():
            percentage = count / stats['total_names'] * 100
            print(f"  {format_type}: {count} ({percentage:.1f}%)")
    
    def process_author_pairs_multithreaded(self, df: pd.DataFrame, max_workers: int = 5) -> pd.DataFrame:
        """
        多线程处理作者合作对数据框中的姓名格式
        
        参数:
            df: 包含UT、person1、organization1、person2、organization2列的DataFrame
            max_workers: 最大线程数
            
        返回:
            pd.DataFrame: 处理后的DataFrame
        """
        required_columns = ['UT', 'person1', 'organization1', 'person2', 'organization2']
        
        # 检查必要列是否存在
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"缺少必要列: {missing_columns}")
        
        print(f"开始多线程处理作者合作对姓名格式，使用 {max_workers} 个线程...")
        
        # 创建结果DataFrame的副本
        result_df = df.copy()
        
        # 定义处理单行的函数
        def process_row(row_tuple):
            idx, row = row_tuple
            for col in ['person1', 'person2']:
                if col in row and pd.notna(row[col]):
                    row[col] = self.name_formatter.format_single_name(row[col])
            return idx, row
        
        # 准备数据
        rows = list(result_df.iterrows())
        
        # 使用多线程处理
        processed_rows = {}
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(process_row, row): row[0] for row in rows}
            
            for future in as_completed(futures):
                idx, processed_row = future.result()
                processed_rows[idx] = processed_row
        
        # 重建DataFrame
        result_df = pd.DataFrame([processed_rows[i] for i in range(len(processed_rows))])
        
        # 获取统计信息
        stats = self.name_formatter.get_statistics(result_df, ['person1', 'person2'])
        self._print_statistics(stats)
        
        return result_df



if __name__ == "__main__":
    # 初始化清洗器，设置线程数为5
    cleaner = QwenVLDataCleaner(
        "D:/research/2025/LLM赋能KG/文献数据/wos/数据清洗/wos_origin_去重后20260120_补充.xlsx",
        max_workers=5,  # 设置线程数
        timeout=60  # 设置超时时间
    )
    
    # 检查API健康状态
    if cleaner.check_api_health():
        print("API连接正常")
        
        # 读取Excel文件
        df = pd.read_excel("D:/research/2025/LLM赋能KG/文献数据/wos/数据清洗/wos_origin_去重后20260120_补充.xlsx")
        
        # 清洗数据并抽取实体（处理C1列），使用多线程
        result_df = cleaner.clean_dataframe(df, "C1")
        result_df.to_excel("D:/research/2025/LLM赋能KG/文献数据/wos/数据清洗/wos_origin_去重后20260120_补充_output.xlsx", index=False)
        
        result_df = pd.read_excel("D:/research/2025/LLM赋能KG/文献数据/wos/数据清洗/wos_origin_去重后20260120_补充_output.xlsx")
        # 展开关系
        result_df['coauthor_pairs'] = result_df['relationships'].apply(cleaner.generate_coauthor_pairs)
                
                                        
        # 展开合作对列表，每个合作对成为一行
        df_exploded = result_df.explode('coauthor_pairs', ignore_index=True)
        
        # 将合作对字典拆分成独立的列
        coauthor_pairs_df = pd.json_normalize(df_exploded['coauthor_pairs'])
        expanded_df = pd.concat([df_exploded[['UT']], coauthor_pairs_df], axis=1)
        
        # 丢弃合作对列为空的行
        expanded_df = expanded_df.dropna(subset=['person1']).reset_index(drop=True)
        
        # 处理作者姓名格式
        processor = AuthorPairProcessor()
        # 可以选择使用多线程版本
        processed_df = processor.process_author_pairs(expanded_df)
        # 或者使用多线程版本
        # processed_df = processor.process_author_pairs_multithreaded(expanded_df, max_workers=5)
        
        processed_df.to_excel("D:/research/2025/LLM赋能KG/文献数据/wos/数据清洗/wos_origin_去重后20260120_补充_expanded.xlsx", index=False)
        
        print("实体抽取完成！")
        
