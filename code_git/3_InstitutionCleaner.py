import re
import pandas as pd
from typing import Tuple, Dict, Any, List
import numpy as np

class InstitutionCleaner:
    """机构数据清洗器"""
    
    def __init__(self):
        # 初始化关键词
        self._init_keywords()
        # 初始化国家相关数据
        self._init_country_data()
    
    def _init_keywords(self):
        """初始化关键词列表（按优先级分层）"""
        # 大学关键词分层（优先级从高到低）
        self.university_keywords_level1 = ['university', 'universität', 'université', 'universidad', '大学', '대학']
        self.university_keywords_level2 = ['college', 'institute of technology', 'politecnico']
        self.university_keywords_level3 = ['school', '学院', '학교']
        
        # 研究机构关键词分层（优先级从高到低）
        self.research_keywords_level1 = ['academy', '研究院']
        self.research_keywords_level2 = ['institute', '研究所']
        self.research_keywords_level3 = ['forschungszentrum', 'center', 'centre', '研究中心']
        self.research_keywords_level4 = ['laboratory', 'lab', '实验室']
        self.research_keywords_level5 = ['association', 'society', '学会', '协会']
        
        # 公司关键词分层（优先级从高到低）
        self.company_keywords_level1 = ['group', '集团']
        self.company_keywords_level2 = [
            'company', 'inc', 'corp', 'co.', 'corporation', 'llc', 
            'gmbh', 'limited', '公司', '有限会社', '株式会社', '기업'
        ]
        
        # 已知研究机构（全名匹配，优先级高于普通关键词）
        self.research_institutions = [
            'national institutes of health',
            'chinese academy of sciences',
            'max planck institute',
            'broad institute',
            'howard hughes medical institute',
            'salk institute',
            'rockefeller university',  # 虽然叫university但是是研究机构
            'scripps research',
            'wellcome trust',
            'cnrs',  # 法国国家科学研究中心
            'inserm',  # 法国国家健康与医学研究院
        ]
        
        # 已知公司（全名匹配，优先级高于普通关键词）
        self.known_companies = [
            'huawei', 'google', 'microsoft', 'apple', 'amazon', 'alibaba', 'ant', 'tiktok', 'bytedance',
            'tencent', 'baidu', 'facebook', 'meta', 'ibm', 'intel', 'samsung',
            'sony', 'panasonic', 'hitachi', 'siemens', 'bosch', 'volkswagen',
            'general electric', 'philips', 'novartis', 'pfizer', 'roche',
            '华为', '谷歌', '微软', '苹果', '亚马逊', '阿里巴巴', '腾讯', '百度'
        ]
        
        # 政府部门关键词
        self.government_keywords = [
            'ministry', 'department', 'agency', 'bureau', 'administration',
            'office', 'authority', 'commission', 'service',
            '部', '厅', '局', '署', '委员会', '政府'
        ]
        
        # 医院关键词
        self.hospital_keywords = [
            'hospital', 'medical center', 'clinic', 'health center',
            '医院', '医疗中心', '诊所', '병원'
        ]
        
        # 编译正则表达式模式以提高效率
        self._compile_patterns()
    
    def _init_country_data(self):
        """初始化国家名称和缩写数据"""
        # 常见国家名称映射（全名到ISO代码）
        self.country_names = {
            'china': 'CN', 'chinese': 'CN', 'united states': 'US', 'usa': 'US', 'united kingdom': 'GB', 'uk': 'GB',
            'germany': 'DE', 'france': 'FR', 'japan': 'JP', 'canada': 'CA', 'australia': 'AU',
            'south korea': 'KR', 'brazil': 'BR', 'india': 'IN', 'russia': 'RU', 'italy': 'IT',
            'spain': 'ES', 'netherlands': 'NL', 'switzerland': 'CH', 'sweden': 'SE',
            'singapore': 'SG', 'taiwan': 'TW', 'hong kong': 'HK', 'macau': 'MO', 'macao': 'MO', 'israel': 'IL',
            'austria': 'AT', 'belgium': 'BE', 'denmark': 'DK', 'finland': 'FI', 'norway': 'NO',
            'new zealand': 'NZ', 'mexico': 'MX', 'south africa': 'ZA', 'argentina': 'AR',
            'chile': 'CL', 'colombia': 'CO', 'egypt': 'EG', 'greece': 'GR', 'hungary': 'HU',
            'indonesia': 'ID', 'malaysia': 'MY', 'philippines': 'PH', 'poland': 'PL',
            'portugal': 'PT', 'saudi arabia': 'SA', 'thailand': 'TH', 'turkey': 'TR',
            'ukraine': 'UA', 'vietnam': 'VN'
        }
        
        # 中国省份和主要城市映射（映射到CN）
        self.chinese_provinces_cities = {
            # 直辖市
            'beijing': 'CN', 'shanghai': 'CN', 'tianjin': 'CN', 'chongqing': 'CN',
            # 省份
            'peking': 'CN', 'tsinghua': 'CN','hebei': 'CN', 'shanxi': 'CN', 'liaoning': 'CN', 'jilin': 'CN', 'heilongjiang': 'CN',
            'jiangsu': 'CN', 'zhejiang': 'CN', 'anhui': 'CN', 'fujian': 'CN', 'jiangxi': 'CN',
            'shandong': 'CN', 'henan': 'CN', 'hubei': 'CN', 'hunan': 'CN', 'guangdong': 'CN',
            'hainan': 'CN', 'sichuan': 'CN', 'guizhou': 'CN', 'yunnan': 'CN', 'shaanxi': 'CN',
            'gansu': 'CN', 'qinghai': 'CN', 'taiwan': 'TW', 'hong kong': 'HK', 'macau': 'MO',
            'inner mongolia': 'CN', 'guangxi': 'CN', 'ningxia': 'CN', 'xinjiang': 'CN', 'tibet': 'CN',
            # 主要城市
            'nanjing': 'CN', 'suzhou': 'CN', 'hangzhou': 'CN', 'ningbo': 'CN', 'wenzhou': 'CN',
            'hefei': 'CN', 'fuzhou': 'CN', 'xiamen': 'CN', 'nanchang': 'CN', 'jinan': 'CN',
            'qingdao': 'CN', 'zhengzhou': 'CN', 'wuhan': 'CN', 'changsha': 'CN', 'guangzhou': 'CN',
            'shenzhen': 'CN', 'dongguan': 'CN', 'chengdu': 'CN', 'xi an': 'CN', 'xian': 'CN'
        }
        
        # 国家代码到完整名称的映射
        self.country_codes = {
            'CN': 'China', 'US': 'United States', 'GB': 'United Kingdom', 'DE': 'Germany',
            'FR': 'France', 'JP': 'Japan', 'CA': 'Canada', 'AU': 'Australia', 'KR': 'South Korea',
            'BR': 'Brazil', 'IN': 'India', 'RU': 'Russia', 'IT': 'Italy', 'ES': 'Spain',
            'NL': 'Netherlands', 'CH': 'Switzerland', 'SE': 'Sweden', 'SG': 'Singapore',
            'TW': 'Taiwan', 'HK': 'Hong Kong', 'MO': 'Macau', 'IL': 'Israel', 'AT': 'Austria', 
            'BE': 'Belgium', 'DK': 'Denmark', 'FI': 'Finland', 'NO': 'Norway', 'NZ': 'New Zealand',
            'MX': 'Mexico', 'ZA': 'South Africa', 'AR': 'Argentina', 'CL': 'Chile',
            'CO': 'Colombia', 'EG': 'Egypt', 'GR': 'Greece', 'HU': 'Hungary', 'ID': 'Indonesia',
            'MY': 'Malaysia', 'PH': 'Philippines', 'PL': 'Poland', 'PT': 'Portugal',
            'SA': 'Saudi Arabia', 'TH': 'Thailand', 'TR': 'Turkey', 'UA': 'Ukraine', 'VN': 'Vietnam'
        }
        
        # 常见双字母单词黑名单（避免误识别为国家代码）
        self.country_code_blacklist = {'in', 'on', 'at', 'to', 'by', 'of', 'as', 'is', 'it', 'an', 'or', 'be', 'we', 'us', 'so', 'no', 'up'}
        
        # 国家名称模式（用于正则表达式匹配）- 修复IN误识别问题
        self.country_patterns = [
            # 美国州缩写模式（后跟邮编）
            (r'\b(A[KLRZ]|C[AOT]|D[CE]|FL|GA|HI|I[ADLN]|K[SY]|LA|M[ADEINOST]|N[CDEHJMVY]|O[HKR]|P[AR]|RI|S[CD]|T[NX]|UT|V[AT]|W[AIVY])\s+\d{5}\b', 'US'),
            # 加拿大省份缩写
            (r'\b(AB|BC|MB|NB|NL|NS|NT|NU|ON|PE|QC|SK|YT)\b', 'CA'),
            # 中国省份和城市（高优先级）
            (r'\b(' + '|'.join(re.escape(province) for province in self.chinese_provinces_cities.keys()) + r')\b', None),
            # 国家缩写（2-3字母）- 使用更严格的边界匹配
            (r'(?<![a-zA-Z])([A-Z]{2,3})(?![a-zA-Z])', None),  # 使用负向lookaround确保不是单词的一部分[1](@ref)
            # 完整国家名称
            (r'\b(' + '|'.join(re.escape(country) for country in self.country_names.keys()) + r')\b', None)
        ]
    
    def _compile_patterns(self):
        """编译常用正则表达式模式"""
        # 清理部门信息的模式
        self.dept_patterns = [
            re.compile(r'^department of [^,]+,?\s*', re.IGNORECASE),
            re.compile(r'^school of [^,]+,?\s*', re.IGNORECASE),
            re.compile(r'^college of [^,]+,?\s*', re.IGNORECASE),
            re.compile(r'^faculty of [^,]+,?\s*', re.IGNORECASE),
            re.compile(r'^institute of [^,]+,?\s*', re.IGNORECASE),
            re.compile(r'^center for [^,]+,?\s*', re.IGNORECASE),
            re.compile(r'^program in [^,]+,?\s*', re.IGNORECASE),
            re.compile(r'^division of [^,]+,?\s*', re.IGNORECASE),
            re.compile(r'^key laboratory of [^,]+,?\s*', re.IGNORECASE),
            re.compile(r'^laboratory of [^,]+,?\s*', re.IGNORECASE),
            re.compile(r'^chair of [^,]+,?\s*', re.IGNORECASE),
            re.compile(r'^section of [^,]+,?\s*', re.IGNORECASE),
            re.compile(r'^unit of [^,]+,?\s*', re.IGNORECASE),
            re.compile(r'^group of [^,]+,?\s*', re.IGNORECASE),
        ]
    
    def extract_country(self, org_str: str) -> Tuple[str, str]:
        """
        从机构字符串中提取国家信息
        
        参数:
            org_str: 原始机构字符串
            
        返回:
            (国家名称, 国家代码) - 如果未识别到国家，则返回("", "")
        """
        if not org_str or pd.isna(org_str) or str(org_str).strip() == '':
            return "", ""
        
        org_str = str(org_str).strip()
        
        # 处理用分号分隔的多个机构
        if ';' in org_str:
            return self._handle_multiple_countries(org_str)
        
        return self._extract_single_country(org_str)
    
    def _handle_multiple_countries(self, org_str: str) -> Tuple[str, str]:
        """处理用分号分隔的多个机构的国家提取"""
        parts = [p.strip() for p in org_str.split(';') if p.strip()]
        extracted_countries = []
        extracted_codes = []
        
        for part in parts:
            country_name, country_code = self._extract_single_country(part)
            if country_name and country_code:
                # 去重
                if country_code not in extracted_codes:
                    extracted_countries.append(country_name)
                    extracted_codes.append(country_code)
        
        if extracted_countries:
            return '; '.join(extracted_countries), '; '.join(extracted_codes)
        
        return "", ""
    
    def _extract_single_country(self, org_str: str) -> Tuple[str, str]:
        """从单个机构字符串中提取国家信息"""
        if not org_str or pd.isna(org_str) or str(org_str).strip() == '':
            return "", ""
        
        org_str_lower = org_str.lower()
        
        # 方法0: 优先检查中国省份和城市（最高优先级）
        for province, country_code in self.chinese_provinces_cities.items():
            # 使用单词边界确保完整匹配[1,4](@ref)
            if re.search(r'\b' + re.escape(province) + r'\b', org_str_lower):
                return self.country_codes.get(country_code, 'China'), country_code
        
        # 方法1: 直接匹配已知国家名称
        for country_name, country_code in self.country_names.items():
            # 使用单词边界确保完整匹配，避免部分匹配[1](@ref)
            if re.search(r'\b' + re.escape(country_name) + r'\b', org_str_lower):
                return self.country_codes.get(country_code, country_name.title()), country_code
        
        # 方法2: 使用正则表达式模式匹配
        for pattern, default_code in self.country_patterns:
            try:
                matches = re.finditer(pattern, org_str, re.IGNORECASE)
                for match in matches:
                    matched_text = match.group(1) if match.groups() else match.group(0)
                    matched_text_lower = matched_text.lower()
                    
                    # 如果是中国省份城市模式
                    if matched_text_lower in self.chinese_provinces_cities:
                        country_code = self.chinese_provinces_cities[matched_text_lower]
                        return self.country_codes.get(country_code, 'China'), country_code
                    
                    # 如果是国家名称模式
                    elif matched_text_lower in self.country_names:
                        country_code = self.country_names[matched_text_lower]
                        return self.country_codes.get(country_code, matched_text_lower.title()), country_code
                    
                    # 如果是国家代码模式
                    elif len(matched_text) in [2, 3]:
                        # 特殊处理：避免将常见单词误识别为国家代码
                        if matched_text.lower() in self.country_code_blacklist:
                            continue
                            
                        if matched_text.upper() in self.country_codes:
                            country_code = matched_text.upper()
                            return self.country_codes[country_code], country_code
                    
                    # 如果有默认代码（如州省代码）
                    elif default_code:
                        return self.country_codes.get(default_code, default_code), default_code
            except re.error:
                continue
        
        # 方法3: 查找常见国家关键词
        country_keywords = {
            'usa': ('United States', 'US'), 'u.s.a.': ('United States', 'US'), 'u.s.': ('United States', 'US'),
            'uk': ('United Kingdom', 'GB'), 'u.k.': ('United Kingdom', 'GB'),
            'prc': ('China', 'CN'), 'p.r.c.': ('China', 'CN'), 'roc': ('Taiwan', 'TW'),
        }
        
        for keyword, (country_name, country_code) in country_keywords.items():
            if keyword in org_str_lower:
                return country_name, country_code
        
        # 方法4: 查找邮编模式（美国、加拿大、英国等）
        zip_patterns = [
            (r'\b\d{5}(-\d{4})?\b', 'US'),  # 美国邮编
            (r'\b[A-Z]\d[A-Z]\s*\d[A-Z]\d\b', 'CA'),  # 加拿大邮编
            (r'\b[A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2}\b', 'GB'),  # 英国邮编
            (r'\b[0-9]{6}\b', 'CN'),  # 中国邮编
        ]
        
        for pattern, country_code in zip_patterns:
            if re.search(pattern, org_str, re.IGNORECASE):
                return self.country_codes.get(country_code, country_code), country_code
        
        # 方法5: 基于机构名称的启发式规则
        # 如果包含中国特有的机构模式，默认为中国
        chinese_institution_patterns = [
            r'\buniversity\s+of\s+shandong\b',
            r'\bshandong\s+university\b',
            r'\b中国\b',
            r'\b中国科学院\b',
            r'\b北京大学\b',
            r'\b清华大学\b',
            r'\bkey laboratory of\b',  # 中国的重点实验室
        ]
        
        for pattern in chinese_institution_patterns:
            if re.search(pattern, org_str, re.IGNORECASE):
                return "China", "CN"
        
        return "", ""
    
    def clean_institution(self, org_str: str) -> Tuple[str, str]:
        """
        从机构字符串中提取主要机构名称和类型
        
        参数:
            org_str: 原始机构字符串
            
        返回:
            (机构名称, 机构类型)
        """
        if not org_str or pd.isna(org_str) or str(org_str).strip() == '':
            return "", "其他"
        
        org_str = str(org_str).strip()
        
        # 去除多余的空格
        org_str = re.sub(r'\s+', ' ', org_str)
        
        # 处理用分号分隔的多个机构
        if ';' in org_str:
            return self._handle_multiple_institutions(org_str)
        
        return self._extract_single_institution(org_str)
    
    def _handle_multiple_institutions(self, org_str: str) -> Tuple[str, str]:
        """处理用分号分隔的多个机构"""
        parts = [p.strip() for p in org_str.split(';') if p.strip()]
        extracted_parts = []
        types = []
        
        for part in parts:
            name, org_type = self._extract_single_institution(part)
            if name and name not in extracted_parts:  # 去重
                extracted_parts.append(name)
                types.append(org_type)
        
        if extracted_parts:
            return '; '.join(extracted_parts), '; '.join(types)
        
        return org_str, "其他"
    
    def _extract_single_institution(self, org_str: str) -> Tuple[str, str]:
        """处理单个机构字符串（按优先级分层匹配）"""
        original_str = org_str
        org_lower = org_str.lower()
        
        # 1. 优先检查已知研究机构（即使包含大学关键词也识别为研究机构）
        for inst in self.research_institutions:
            if inst in org_lower:
                # 构建精确匹配模式（考虑单词边界）[1](@ref)
                pattern = r'\b' + re.escape(inst) + r'\b'
                match = re.search(pattern, org_str, re.IGNORECASE)
                if match:
                    # 提取包含该机构名的最小片段
                    start_idx = match.start()
                    end_idx = match.end()
                    
                    # 向前扩展直到遇到逗号、分号或开头
                    start = start_idx
                    while start > 0 and org_str[start-1] not in [',', ';']:
                        start -= 1
                    
                    # 向后扩展直到遇到逗号、分号或结尾
                    end = end_idx
                    while end < len(org_str) and org_str[end] not in [',', ';']:
                        end += 1
                    
                    extracted = org_str[start:end].strip()
                    extracted = self._clean_department_info(extracted)
                    return extracted, "研究机构"
        
        # 2. 检查已知公司
        for company in self.known_companies:
            if company in org_lower:
                pattern = r'\b' + re.escape(company) + r'\b'
                match = re.search(pattern, org_str, re.IGNORECASE)
                if match:
                    start_idx = match.start()
                    end_idx = match.end()
                    
                    start = start_idx
                    while start > 0 and org_str[start-1] not in [',', ';']:
                        start -= 1
                    
                    end = end_idx
                    while end < len(org_str) and org_str[end] not in [',', ';']:
                        end += 1
                    
                    extracted = org_str[start:end].strip()
                    extracted = self._clean_department_info(extracted)
                    return extracted, "公司"
        
        # 3. 检查大学关键词（按优先级分层）
        university_keywords = [
            self.university_keywords_level1,
            self.university_keywords_level2,
            self.university_keywords_level3
        ]
        
        for level, keywords in enumerate(university_keywords, 1):
            for keyword in keywords:
                if keyword in org_lower:
                    # 构建精确匹配模式（考虑单词边界）[1](@ref)
                    pattern = r'\b' + re.escape(keyword) + r'\b'
                    match = re.search(pattern, org_str, re.IGNORECASE)
                    if match:
                        start_idx = match.start()
                        end_idx = match.end()
                        
                        # 向前扩展（但不超过100字符，避免过长）
                        start = max(0, start_idx - 100)
                        context = org_str[start:start_idx]
                        # 查找最近的逗号/分号
                        comma_pos = context.rfind(',')
                        semicolon_pos = context.rfind(';')
                        if comma_pos != -1 or semicolon_pos != -1:
                            start = start + max(comma_pos, semicolon_pos) + 1
                        else:
                            # 如果没有逗号，尝试找"and"或"&"等连接词
                            and_pos = context.rfind(' and ')
                            amp_pos = context.rfind(' & ')
                            if and_pos != -1 or amp_pos != -1:
                                start = start + max(and_pos, amp_pos) + 5
                            else:
                                # 修复点：从前往后扫描第一个大写字母开头（机构名通常以大写字母起始）
                                found = False
                                for i in range(0, len(context)):
                                    if context[i].isupper() and (i == 0 or not context[i-1].isalpha()):
                                        start += i  # 调整到第一个大写字母位置
                                        found = True
                                        break
                                if not found:
                                    # 如果未找到大写字母，保持当前start
                                    pass
                        
                        # 向后扩展直到逗号/分号
                        end = end_idx
                        while end < len(org_str) and org_str[end] not in [',', ';']:
                            end += 1
                        
                        extracted = org_str[start:end].strip()
                        extracted = self._clean_department_info(extracted)
                        return extracted, "大学"
        
        # 4. 检查公司关键词（按优先级分层）
        company_keywords = [
            self.company_keywords_level1,
            self.company_keywords_level2
        ]
        
        for level, keywords in enumerate(company_keywords, 1):
            for keyword in keywords:
                # 特殊处理公司关键词中的点（如co.）
                keyword_pattern = keyword.replace('.', r'\.?')
                if re.search(r'\b' + keyword_pattern + r'\b', org_lower):
                    # 构建精确匹配模式
                    pattern = r'(\b' + re.escape(keyword).replace('.', r'\.?') + r'\b)'
                    match = re.search(pattern, org_str, re.IGNORECASE)
                    if match:
                        start_idx = match.start()
                        end_idx = match.end()
                        
                        start = start_idx
                        while start > 0 and org_str[start-1] not in [',', ';']:
                            start -= 1
                        
                        end = end_idx
                        while end < len(org_str) and org_str[end] not in [',', ';']:
                            end += 1
                        
                        extracted = org_str[start:end].strip()
                        extracted = self._clean_department_info(extracted)
                        return extracted, "公司"
        
        # 5. 检查研究机构关键词（按优先级分层）
        research_keywords = [
            self.research_keywords_level1,
            self.research_keywords_level2,
            self.research_keywords_level3,
            self.research_keywords_level4,
            self.research_keywords_level5
        ]
        
        for level, keywords in enumerate(research_keywords, 1):
            for keyword in keywords:
                if keyword in org_lower:
                    pattern = r'(\b' + re.escape(keyword) + r'\b)'
                    match = re.search(pattern, org_str, re.IGNORECASE)
                    if match:
                        start_idx = match.start()
                        end_idx = match.end()
                        
                        start = start_idx
                        while start > 0 and org_str[start-1] not in [',', ';']:
                            start -= 1
                        
                        end = end_idx
                        while end < len(org_str) and org_str[end] not in [',', ';']:
                            end += 1
                        
                        extracted = org_str[start:end].strip()
                        extracted = self._clean_department_info(extracted)
                        return extracted, "研究机构"
        
        # 6. 检查政府部门
        for keyword in self.government_keywords:
            if keyword in org_lower:
                pattern = r'(\b' + re.escape(keyword) + r'\b)'
                match = re.search(pattern, org_str, re.IGNORECASE)
                if match:
                    start_idx = match.start()
                    end_idx = match.end()
                    
                    start = start_idx
                    while start > 0 and org_str[start-1] not in [',', ';']:
                        start -= 1
                    
                    end = end_idx
                    while end < len(org_str) and org_str[end] not in [',', ';']:
                        end += 1
                    
                    extracted = org_str[start:end].strip()
                    return extracted, "政府"
        
        # 7. 检查医院
        for keyword in self.hospital_keywords:
            if keyword in org_lower:
                pattern = r'(\b' + re.escape(keyword) + r'\b)'
                match = re.search(pattern, org_str, re.IGNORECASE)
                if match:
                    start_idx = match.start()
                    end_idx = match.end()
                    
                    start = start_idx
                    while start > 0 and org_str[start-1] not in [',', ';']:
                        start -= 1
                    
                    end = end_idx
                    while end < len(org_str) and org_str[end] not in [',', ';']:
                        end += 1
                    
                    extracted = org_str[start:end].strip()
                    return extracted, "医院"
        
        # 8. 默认处理：取第一个逗号前的部分
        parts = org_str.split(',')
        if parts:
            first_part = parts[0].strip()
            # 如果第一部分包含常见机构类型词，则直接返回
            org_lower_first = first_part.lower()
            
            # 检查是否有明显的大学特征
            if any(re.search(r'\b' + re.escape(kw) + r'\b', org_lower_first) for kw in 
                   self.university_keywords_level1 + 
                   self.university_keywords_level2 + 
                   self.university_keywords_level3):
                cleaned = self._clean_department_info(first_part)
                return cleaned, "大学"
            
            # 检查是否有明显的研究机构特征
            if any(re.search(r'\b' + re.escape(kw) + r'\b', org_lower_first) for kw in 
                   self.research_keywords_level1 + 
                   self.research_keywords_level2 + 
                   self.research_keywords_level3 + 
                   self.research_keywords_level4 + 
                   self.research_keywords_level5):
                return first_part, "研究机构"
            
            # 检查是否有明显的公司特征
            if any(re.search(r'\b' + re.escape(kw) + r'\b', org_lower_first) for kw in 
                   self.company_keywords_level1 + 
                   self.company_keywords_level2):
                return first_part, "公司"
            
            # 检查是否有明显的政府特征
            if any(re.search(r'\b' + re.escape(kw) + r'\b', org_lower_first) for kw in self.government_keywords):
                return first_part, "政府"
            
            # 检查是否有明显的医院特征
            if any(re.search(r'\b' + re.escape(kw) + r'\b', org_lower_first) for kw in self.hospital_keywords):
                return first_part, "医院"
            
            # 否则返回第一部分
            return first_part, "其他"
        
        return original_str, "其他"
    
    def _clean_department_info(self, org_name: str) -> str:
        """清理部门信息，只保留主要机构名称"""
        cleaned = org_name
        
        # 移除常见的部门前缀
        for pattern in self.dept_patterns:
            cleaned = pattern.sub('', cleaned)
        
        # 移除常见的后缀
        suffixes_to_remove = [
            r', department of [^,]+\s*$',
            r', school of [^,]+\s*$',
            r', faculty of [^,]+\s*$',
            r', college of [^,]+\s*$',
        ]
        
        for suffix_pattern in suffixes_to_remove:
            cleaned = re.sub(suffix_pattern, '', cleaned, flags=re.IGNORECASE)
        
        # 移除多余的逗号和空格
        cleaned = re.sub(r'^[\s,]+|[\s,]+$', '', cleaned)
        cleaned = re.sub(r'\s+,', ',', cleaned)
        
        # 如果清理后为空，返回原值
        if cleaned.strip():
            return cleaned.strip()
        return org_name.strip()
    
    def clean_dataframe(self, df: pd.DataFrame, 
                       org_cols: list = ['organization1', 'organization2']) -> pd.DataFrame:
        """
        清洗DataFrame中的机构列，并合并相同作者的机构，删除自合作数据
        
        参数:
            df: 输入DataFrame
            org_cols: 需要清洗的机构列名列表
            
        返回:
            清洗后的DataFrame，新增清洗后的机构名称、类型和国家列
        """
        result_df = df.copy()
        
        for org_col in org_cols:
            if org_col in df.columns:
                # 应用机构清洗函数
                cleaned_results = result_df[org_col].apply(self.clean_institution)
                
                # 拆分成机构名称和类型两列
                result_df[f'{org_col}_cleaned'] = cleaned_results.apply(lambda x: x[0] if isinstance(x, tuple) else '')
                result_df[f'{org_col}_type'] = cleaned_results.apply(lambda x: x[1] if isinstance(x, tuple) else '其他')
                
                # 提取国家信息
                country_results = result_df[org_col].apply(self.extract_country)
                result_df[f'{org_col}_country'] = country_results.apply(lambda x: x[0] if isinstance(x, tuple) else '')
                result_df[f'{org_col}_country_code'] = country_results.apply(lambda x: x[1] if isinstance(x, tuple) else '')
            else:
                print(f"警告: 列 '{org_col}' 不存在于DataFrame中")
        
        return result_df


if __name__ == "__main__":
    # 运行示例
    # 创建DataFrame
    df = pd.read_excel("D:/research/2025/LLM赋能KG/文献数据/wos/数据清洗/all_authers_expanded.xlsx")
    
    print("原始数据:")
    print(df[['UT', 'person1', 'organization1', 'person2', 'organization2']].head().to_string())
    print("\n" + "="*100)
    
    # 创建清洗器
    cleaner = InstitutionCleaner()
    
    # 清洗机构数据
    cleaned_df = cleaner.clean_dataframe(df)
    
    """ 20260125没有合作者的数据清洗
    df_no_co = pd.read_excel("D:/research/2025/LLM赋能KG/文献数据/wos/数据清洗/no_co_auther.xlsx")
    # 创建清洗器
    cleaner_no_co = InstitutionCleaner()
    
    # 清洗机构数据
    cleaned_df_no_co = cleaner_no_co.clean_dataframe(df_no_co,['organization'])
    cleaned_df_no_co.to_excel("D:/research/2025/LLM赋能KG/文献数据/wos/数据清洗/no_co_auther_institutioncleaner_20260127.xlsx", index=False)

    """


    print("\n清洗后的数据:")
    # 只显示相关列
    display_cols = ['UT', 'person1', 'organization1', 'organization1_cleaned', 
                   'organization1_type', 'person2', 'organization2', 
                   'organization2_cleaned', 'organization2_type']
    
    # 确保列存在
    available_cols = [col for col in display_cols if col in cleaned_df.columns]
    print(cleaned_df[available_cols].head().to_string())
    
    print("\n" + "="*100)
    print("机构类型统计:")
    for col in ['organization1_type', 'organization2_type']:
        if col in cleaned_df.columns:
            print(f"\n{col}:")
            print(cleaned_df[col].value_counts())
    
    # 保存结果
    cleaned_df.to_excel("D:/research/2025/LLM赋能KG/文献数据/wos/数据清洗/all_authers_expanded_institutioncleaner_20261130.xlsx", index=False)
    print("数据清洗完成并已保存！")