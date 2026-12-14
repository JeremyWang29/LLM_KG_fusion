import pandas as pd
import numpy as np
from collections import defaultdict, Counter
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import time
import hashlib
import warnings
from datasketch import MinHash, MinHashLSH

def validate_required_columns(df):
    """
    验证DataFrame是否包含必要的列
    """
    required_columns = ['person1', 'organization1_cleaned', 'person2', 'organization2_cleaned']
    
    # 检查是否有UT或类似列作为唯一标识
    possible_ut_columns = ['UT', 'ut', 'id', 'ID', 'WOS ID', 'WOS_ID', 'WOSID', 'unique_id']
    ut_column = None
    for col in possible_ut_columns:
        if col in df.columns:
            ut_column = col
            break
    
    if ut_column is None:
        # 尝试自动识别UT列 - 通常包含"UT"或"ID"的列
        for col in df.columns:
            if 'ut' in col.lower() or 'id' in col.lower():
                ut_column = col
                break
    
    if ut_column is None:
        # 如果还是找不到，创建一个默认的UT列
        warnings.warn("未找到UT列，将创建默认UT列（行索引）")
        df = df.copy()
        df['UT'] = [f"ROW_{i}" for i in range(len(df))]
        ut_column = 'UT'
    
    # 验证其他必要列
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"DataFrame缺少必要列: {missing_columns}")
    
    return df, ut_column

def extract_abbreviations(org_names):
    """
    从机构名称中提取可能的缩写和全称映射
    """
    abbreviation_map = {}
    # 模式1: "Full Name (ABBREV)"
    pattern1 = r'(.*)\(([^)]+)\)'
    # 模式2: "ABBREV - Full Name"
    pattern2 = r'([A-Z0-9.]{2,6})\s*[-–]\s*(.+)'
    
    for name in org_names:
        if not name or str(name).lower() == 'nan' or str(name).strip() == '':
            continue
        # 尝试模式1
        match = re.search(pattern1, name)
        if match:
            full_name = match.group(1).strip()
            abbrev = match.group(2).strip()
            if len(full_name) > len(abbrev) * 1.5 and len(abbrev) >= 2:
                abbreviation_map[abbrev] = full_name
        
        # 尝试模式2
        match = re.search(pattern2, name)
        if match:
            abbrev = match.group(1).strip()
            full_name = match.group(2).strip()
            if len(full_name) > len(abbrev) * 1.5 and len(abbrev) >= 2:
                abbreviation_map[abbrev] = full_name
    
    # 尝试从名称中提取可能的缩写（如"UCLA"）
    for name in org_names:
        if not name or str(name).lower() == 'nan' or str(name).strip() == '':
            continue
        abbrevs = re.findall(r'\b[A-Z]{2,4}\b', name)
        for abbrev in abbrevs:
            if abbrev.lower() not in ['and', 'the', 'for', 'inc', 'corp', 'co', 'ltd']:
                if abbrev in name and len(name) > len(abbrev) * 2:
                    abbreviation_map[abbrev] = name
    
    return abbreviation_map

def expand_abbreviation(name, abbreviation_map):
    """
    扩展名称中的缩写
    """
    if not name or str(name).lower() == 'nan' or str(name).strip() == '':
        return ''
    
    # 直接匹配
    if name in abbreviation_map:
        return abbreviation_map[name]
    
    # 替换名称中的缩写
    words = re.findall(r'\b\w+\b', name)
    expanded_words = []
    for word in words:
        # 检查是否为可能的缩写
        if word.isupper() and 2 <= len(word) <= 4 and word not in ['AND', 'THE', 'FOR', 'INC', 'CORP']:
            if word in abbreviation_map:
                expanded_words.append(abbreviation_map[word])
            else:
                expanded_words.append(word)
        else:
            expanded_words.append(word)
    
    return ' '.join(expanded_words)

def get_most_complete_name(names):
    """
    从一组相似的机构名称中选择最完整的名称（最长的）
    """
    return max(names, key=len)

def preprocess_org_name(name):
    """
    预处理机构名称，用于MinHash
    """
    if not name or str(name).lower() == 'nan' or str(name).strip() == '':
        return []
    
    # 转换为小写，移除标点
    name = re.sub(r'[^\w\s]', ' ', str(name).lower())
    
    # 移除常见停用词
    stopwords = {'the', 'of', 'and', 'in', 'on', 'at', 'for', 'to', 'with', 'by', 'a', 'an'}
    words = [word for word in name.split() if word not in stopwords and len(word) > 1]
    
    return words

def merge_orgs_by_similarity_optimized(org_names, threshold=0.8, num_perm=128):
    """
    优化版机构合并 - 使用MinHash LSH提高效率
    """
    if not org_names:
        return {}
    
    # 过滤空值
    valid_orgs = [org for org in org_names if org and str(org).lower() != 'nan' and str(org).strip() != '']
    if not valid_orgs:
        return {}
    
    # 提取缩写映射
    abbreviation_map = extract_abbreviations(valid_orgs)
    
    # 按首字母和长度分组，减少比较次数
    groups = defaultdict(list)
    for name in valid_orgs:
        if not name or str(name).lower() == 'nan' or str(name).strip() == '':
            continue
        # 使用首字母和长度范围作为分组键
        first_char = str(name)[0].lower()
        length_group = len(str(name)) // 10  # 每10个字符为一组，减少组数
        groups[(first_char, length_group)].append(str(name))
    
    # 创建合并映射
    merge_map = {}
    
    # 对每个组内进行比较
    for group_key, group_names in groups.items():
        if len(group_names) <= 1:
            for name in group_names:
                merge_map[name] = name
            continue
        
        # 如果组内数量较大，使用MinHash LSH
        if len(group_names) > 50:
            # 创建LSH索引
            lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
            minhashes = {}
            
            # 为每个机构创建MinHash
            for name in group_names:
                words = preprocess_org_name(expand_abbreviation(name, abbreviation_map))
                if not words:
                    continue
                
                m = MinHash(num_perm=num_perm)
                for word in words:
                    m.update(word.encode('utf8'))
                minhashes[name] = m
                lsh.insert(name, m)
            
            # 查找相似项并合并
            processed = set()
            for name in group_names:
                if name in processed:
                    continue
                
                # 查找相似项
                result = lsh.query(minhashes[name])
                similar_names = [n for n in result if n not in processed]
                
                # 选择最完整的名称
                most_complete = get_most_complete_name(similar_names)
                
                # 更新合并映射
                for n in similar_names:
                    merge_map[n] = most_complete
                    processed.add(n)
        else:
            # 对小规模组，使用TF-IDF
            expanded_names = [expand_abbreviation(name, abbreviation_map) for name in group_names]
            
            # 计算TF-IDF
            vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
            try:
                tfidf_matrix = vectorizer.fit_transform(expanded_names)
                cosine_sim = cosine_similarity(tfidf_matrix)
                
                # 处理组内的相似度
                processed = set()
                for i in range(len(group_names)):
                    name1 = group_names[i]
                    if name1 in processed:
                        continue
                    
                    most_complete = name1
                    similar_names = [name1]
                    processed.add(name1)
                    
                    for j in range(i+1, len(group_names)):
                        name2 = group_names[j]
                        if name2 in processed:
                            continue
                        
                        # 检查相似度
                        if cosine_sim[i][j] >= threshold:
                            similar_names.append(name2)
                            processed.add(name2)
                            # 选择更长的名称
                            if len(name2) > len(most_complete):
                                most_complete = name2
                    
                    # 将所有相似的名称映射到最完整的名称
                    for name in similar_names:
                        merge_map[name] = most_complete
            except:
                # 如果TF-IDF失败，使用简单长度比较
                for i, name1 in enumerate(group_names):
                    if name1 in processed:
                        continue
                    most_complete = name1
                    for j in range(i+1, len(group_names)):
                        name2 = group_names[j]
                        if len(name2) > len(most_complete):
                            most_complete = name2
                    for name in group_names:
                        merge_map[name] = most_complete
                        processed.add(name)
    
    return merge_map

def merge_orgs_in_df(df):
    """
    执行机构共指消解并在DataFrame中应用
    """
    print("机构共指消解开始...")
    start_time = time.time()
    
    # 获取所有唯一的机构名称
    all_orgs = set()
    for _, row in df.iterrows():
        orgs1 = [org.strip() for org in str(row['organization1_cleaned']).split(';') 
                if org.strip() and org.strip().lower() != 'nan' and org.strip() != '']
        orgs2 = [org.strip() for org in str(row['organization2_cleaned']).split(';') 
                if org.strip() and org.strip().lower() != 'nan' and org.strip() != '']
        all_orgs.update(orgs1 + orgs2)
    
    all_orgs = list(all_orgs)
    print(f"发现 {len(all_orgs)} 个唯一机构名称")
    
    # 合并机构
    org_merge_map = merge_orgs_by_similarity_optimized(all_orgs)
    print(f"机构合并完成，共合并为 {len(set(org_merge_map.values()))} 个唯一机构")
    
    # 在DataFrame中应用机构合并
    def replace_orgs(org_str):
        if pd.isna(org_str) or str(org_str).strip() == '' or str(org_str).lower() == 'nan':
            return ''
        orgs = [org.strip() for org in str(org_str).split(';') 
                if org.strip() and org.strip().lower() != 'nan' and org.strip() != '']
        merged_orgs = set()
        for org in orgs:
            if org in org_merge_map:
                merged_orgs.add(org_merge_map[org])
            else:
                merged_orgs.add(org)
        return ';'.join(sorted(merged_orgs))
    
    df['organization1_cleaned'] = df['organization1_cleaned'].apply(replace_orgs)
    df['organization2_cleaned'] = df['organization2_cleaned'].apply(replace_orgs)
    
    print(f"机构共指消解完成，耗时 {time.time() - start_time:.2f} 秒")
    return df

def standardize_name(name):
    """
    标准化作者姓名格式
    """
    if pd.isna(name) or str(name).strip() == '' or str(name).lower() == 'nan':
        return ''
    
    # 检查是否有逗号，可能是 "Last, First" 格式
    if ',' in name:
        parts = [p.strip() for p in name.split(',')]
        if len(parts) >= 2:
            first_name = ' '.join(parts[1:])
            last_name = parts[0]
            return f"{first_name} {last_name}".strip()
    
    return name.strip()

def extract_name_parts(name):
    """
    提取姓氏和名字
    返回 (first_name, last_name)
    """
    if pd.isna(name) or str(name).strip() == '' or str(name).lower() == 'nan':
        return ('', '')
    
    # 标准化名称
    name = standardize_name(name)
    if not name:
        return ('', '')
    
    # 分割名字
    parts = name.split()
    if not parts:
        return ('', '')
    
    # 最后一个词通常是姓氏
    last_name = parts[-1]
    first_name = ' '.join(parts[:-1])
    
    return (first_name, last_name)

def get_name_initials(name):
    """
    获取名字的缩写，如 "John Smith" -> "J. Smith"
    """
    first_name, last_name = extract_name_parts(name)
    
    # 如果没有名字，直接返回姓氏
    if not first_name:
        return last_name
    
    # 获取名字的首字母
    initials = '.'.join([n[0] for n in first_name.split()]) + '.'
    return f"{initials} {last_name}".strip()

def build_author_entity_network_optimized(df, ut_column):
    """
    优化版：构建作者实体网络，使用更高效的数据结构
    """
    # 为作者和机构分配整数ID，减少内存占用
    author_to_id = {}
    org_to_id = {}
    id_to_author = {}
    id_to_org = {}
    author_counter = 0
    org_counter = 0
    
    # 第一遍：收集所有作者和机构，分配ID
    for _, row in df.iterrows():
        # 处理person1
        author1 = str(row['person1']).strip()
        if author1 and author1.lower() != 'nan':
            if author1 not in author_to_id:
                author_to_id[author1] = author_counter
                id_to_author[author_counter] = author1
                author_counter += 1
        
        # 处理person2
        author2 = str(row['person2']).strip()
        if author2 and author2.lower() != 'nan':
            if author2 not in author_to_id:
                author_to_id[author2] = author_counter
                id_to_author[author_counter] = author2
                author_counter += 1
        
        # 处理机构
        orgs1 = [org.strip() for org in str(row['organization1_cleaned']).split(';') 
                if org.strip() and org.strip().lower() != 'nan' and org.strip() != '']
        orgs2 = [org.strip() for org in str(row['organization2_cleaned']).split(';') 
                if org.strip() and org.strip().lower() != 'nan' and org.strip() != '']
        
        for org in orgs1 + orgs2:
            if org and org not in org_to_id:
                org_to_id[org] = org_counter
                id_to_org[org_counter] = org
                org_counter += 1
    
    print(f"共识别 {len(author_to_id)} 位作者和 {len(org_to_id)} 个机构")
    
    # 第二遍：构建合作者关系
    # 使用稀疏表示：author_org -> set of collaborators (仅姓名)
    author_org_collaborators = defaultdict(set)
    
    # 也构建UT到作者-机构的映射，用于后续结果生成
    ut_author_org = defaultdict(set)
    
    for _, row in df.iterrows():
        # 跳过空值
        author1 = str(row['person1']).strip()
        author2 = str(row['person2']).strip()
        
        if not author1 or author1.lower() == 'nan' or not author2 or author2.lower() == 'nan':
            continue
        
        # 获取机构
        orgs1 = [org.strip() for org in str(row['organization1_cleaned']).split(';') 
                if org.strip() and org.strip().lower() != 'nan' and org.strip() != '']
        orgs2 = [org.strip() for org in str(row['organization2_cleaned']).split(';') 
                if org.strip() and org.strip().lower() != 'nan' and org.strip() != '']
        
        # 确保UT值有效
        ut_value = str(row[ut_column]).strip()
        if not ut_value or ut_value.lower() == 'nan':
            continue
        
        # 为author1的每个机构添加author2作为合作者（仅记录姓名）
        for org1 in orgs1:
            if org1 not in org_to_id:
                continue
            author_org1 = (author_to_id[author1], org_to_id[org1])
            ut_author_org[ut_value].add(author_org1)
            
            # 仅记录合作者姓名
            if author2 in author_to_id:
                author_org_collaborators[author_org1].add(author_to_id[author2])
        
        # 为author2的每个机构添加author1作为合作者（仅记录姓名）
        for org2 in orgs2:
            if org2 not in org_to_id:
                continue
            author_org2 = (author_to_id[author2], org_to_id[org2])
            ut_author_org[ut_value].add(author_org2)
            
            # 仅记录合作者姓名
            if author1 in author_to_id:
                author_org_collaborators[author_org2].add(author_to_id[author1])
    
    # 创建实体ID映射
    entity_id_map = {}
    entity_info = {}
    entity_counter = 0
    
    # 为每个"作者+机构"组合创建实体
    for author_org in author_org_collaborators.keys():
        author_id, org_id = author_org
        entity_id = entity_counter
        entity_id_map[author_org] = entity_id
        entity_info[entity_id] = {
            'author_id': author_id,
            'organizations': {org_id},
            'collaborators': author_org_collaborators[author_org]  # 仅存储合作者ID
        }
        entity_counter += 1
    
    # 添加没有合作者的实体（理论上不应该有，但以防万一）
    for ut, author_orgs in ut_author_org.items():
        for author_org in author_orgs:
            if author_org not in author_org_collaborators:
                author_id, org_id = author_org
                entity_id = entity_counter
                entity_id_map[author_org] = entity_id
                entity_info[entity_id] = {
                    'author_id': author_id,
                    'organizations': {org_id},
                    'collaborators': set()
                }
                entity_counter += 1
    
    return entity_info, entity_id_map, id_to_author, id_to_org, author_to_id, org_to_id, ut_author_org

def merge_author_entities_optimized(entity_info, id_to_author, id_to_org, common_collab_threshold=1):
    """
    优化版：合并作者实体，使用LSH加速
    """
    print("开始合并作者实体...")
    start_time = time.time()
    
    # 按作者姓名分组
    author_groups = defaultdict(list)
    for eid, info in entity_info.items():
        author_id = info['author_id']
        author_groups[author_id].append(eid)
    
    print(f"按作者姓名分组完成，共 {len(author_groups)} 个作者组")
    
    # 创建实体ID到合并后ID的映射
    merge_map = {eid: eid for eid in entity_info.keys()}
    
    # 为每个作者组构建LSH索引
    for author_id, eids in author_groups.items():
        if len(eids) <= 1:
            continue
        
        # 如果组内实体数量较大，使用LSH
        if len(eids) > 20:
            # 创建LSH索引
            lsh = MinHashLSH(threshold=0.3, num_perm=128)
            minhashes = {}
            
            # 为每个实体创建MinHash（基于合作者）
            for eid in eids:
                m = MinHash(num_perm=128)
                for collab_id in entity_info[eid]['collaborators']:
                    # 使用哈希确保一致性
                    collab_hash = hashlib.md5(str(collab_id).encode()).hexdigest()
                    m.update(collab_hash.encode('utf8'))
                minhashes[eid] = m
                lsh.insert(eid, m)
            
            # 查找相似项并合并
            processed = set()
            for eid in eids:
                if eid in processed:
                    continue
                
                # 查找相似项
                result = lsh.query(minhashes[eid])
                similar_eids = [e for e in result if e not in processed]
                
                # 选择最完整的名称（实际上这里作者ID相同，名称也相同）
                canonical_id = eid
                new_orgs = set()
                new_collabs = set()
                
                # 合并机构和合作者
                for e in similar_eids:
                    new_orgs.update(entity_info[e]['organizations'])
                    new_collabs.update(entity_info[e]['collaborators'])
                    merge_map[e] = canonical_id
                
                # 更新合并后的实体信息
                entity_info[canonical_id]['organizations'] = new_orgs
                entity_info[canonical_id]['collaborators'] = new_collabs
                
                processed.update(similar_eids)
        else:
            # 对小规模组，使用精确比较
            processed = set()
            for i in range(len(eids)):
                eid1 = eids[i]
                if eid1 in processed:
                    continue
                
                canonical1 = merge_map[eid1]
                info1 = entity_info[canonical1]
                
                for j in range(i+1, len(eids)):
                    eid2 = eids[j]
                    if eid2 in processed:
                        continue
                    
                    canonical2 = merge_map[eid2]
                    info2 = entity_info[canonical2]
                    
                    # 如果已经合并，跳过
                    if canonical1 == canonical2:
                        continue
                    
                    # 规则1: 机构有重叠
                    if info1['organizations'] & info2['organizations']:
                        # 合并
                        new_orgs = info1['organizations'] | info2['organizations']
                        new_collabs = info1['collaborators'] | info2['collaborators']
                        
                        # 选择更长的姓名（这里实际上作者ID相同）
                        merge_map[eid2] = canonical1
                        entity_info[canonical1]['organizations'] = new_orgs
                        entity_info[canonical1]['collaborators'] = new_collabs
                        processed.add(eid2)
                        continue
                    
                    # 规则2: 机构没有重叠，但有共同合作者（仅需姓名相同）
                    common_collabs = info1['collaborators'] & info2['collaborators']
                    if len(common_collabs) >= common_collab_threshold:
                        # 合并
                        new_orgs = info1['organizations'] | info2['organizations']
                        new_collabs = info1['collaborators'] | info2['collaborators']
                        
                        # 选择更长的姓名
                        merge_map[eid2] = canonical1
                        entity_info[canonical1]['organizations'] = new_orgs
                        entity_info[canonical1]['collaborators'] = new_collabs
                        processed.add(eid2)
    
    # 处理姓名缩写的情况
    # 首先，创建姓名到标准化名称的映射
    name_to_initials = {}
    for author_id, name in id_to_author.items():
        initials = get_name_initials(name)
        name_to_initials[author_id] = initials
    
    # 按缩写姓名分组
    initials_groups = defaultdict(list)
    for author_id, initials in name_to_initials.items():
        initials_groups[initials].append(author_id)
    
    # 按缩写姓名分组合并
    for initials, author_ids in initials_groups.items():
        if len(author_ids) <= 1:
            continue
        
        # 收集所有相关实体ID
        eids = []
        for author_id in author_ids:
            if author_id in author_groups:
                eids.extend(author_groups[author_id])
        
        if len(eids) <= 1:
            continue
        
        # 如果组内实体数量较大，使用LSH
        if len(eids) > 20:
            # 创建LSH索引
            lsh = MinHashLSH(threshold=0.3, num_perm=128)
            minhashes = {}
            
            # 为每个实体创建MinHash（基于合作者）
            for eid in eids:
                m = MinHash(num_perm=128)
                for collab_id in entity_info[eid]['collaborators']:
                    # 使用哈希确保一致性
                    collab_hash = hashlib.md5(str(collab_id).encode()).hexdigest()
                    m.update(collab_hash.encode('utf8'))
                minhashes[eid] = m
                lsh.insert(eid, m)
            
            # 查找相似项并合并
            processed = set()
            for eid in eids:
                if eid in processed:
                    continue
                
                # 查找相似项
                result = lsh.query(minhashes[eid])
                similar_eids = [e for e in result if e not in processed]
                
                if len(similar_eids) > 1:
                    # 选择最完整的姓名
                    canonical_eid = max(similar_eids, key=lambda e: len(id_to_author[entity_info[e]['author_id']]))
                    canonical_author_id = entity_info[canonical_eid]['author_id']
                    
                    new_orgs = set()
                    new_collabs = set()
                    
                    # 合并机构和合作者
                    for e in similar_eids:
                        new_orgs.update(entity_info[e]['organizations'])
                        new_collabs.update(entity_info[e]['collaborators'])
                        merge_map[e] = canonical_eid
                        # 更新作者ID为最完整的名称
                        entity_info[e]['author_id'] = canonical_author_id
                    
                    # 更新合并后的实体信息
                    entity_info[canonical_eid]['author_id'] = canonical_author_id
                    entity_info[canonical_eid]['organizations'] = new_orgs
                    entity_info[canonical_eid]['collaborators'] = new_collabs
                    
                    processed.update(similar_eids)
        else:
            # 对小规模组，使用精确比较
            processed = set()
            for i in range(len(eids)):
                eid1 = eids[i]
                if eid1 in processed:
                    continue
                
                canonical1 = merge_map[eid1]
                info1 = entity_info[canonical1]
                
                for j in range(i+1, len(eids)):
                    eid2 = eids[j]
                    if eid2 in processed:
                        continue
                    
                    canonical2 = merge_map[eid2]
                    info2 = entity_info[canonical2]
                    
                    # 如果已经合并，跳过
                    if canonical1 == canonical2:
                        continue
                    
                    # 规则1: 机构有重叠
                    if info1['organizations'] & info2['organizations']:
                        # 选择更长的姓名
                        if len(id_to_author[info1['author_id']]) > len(id_to_author[info2['author_id']]):
                            canonical_id = canonical1
                            entity_info[canonical1]['author_id'] = info1['author_id']
                        else:
                            canonical_id = canonical2
                            entity_info[canonical2]['author_id'] = info2['author_id']
                        
                        # 合并
                        new_orgs = info1['organizations'] | info2['organizations']
                        new_collabs = info1['collaborators'] | info2['collaborators']
                        
                        merge_map[eid2] = canonical_id
                        entity_info[canonical_id]['organizations'] = new_orgs
                        entity_info[canonical_id]['collaborators'] = new_collabs
                        processed.add(eid2)
                        continue
                    
                    # 规则2: 机构没有重叠，但有共同合作者（仅需姓名相同）
                    common_collabs = info1['collaborators'] & info2['collaborators']
                    if len(common_collabs) >= common_collab_threshold:
                        # 选择更长的姓名
                        if len(id_to_author[info1['author_id']]) > len(id_to_author[info2['author_id']]):
                            canonical_id = canonical1
                            entity_info[canonical1]['author_id'] = info1['author_id']
                        else:
                            canonical_id = canonical2
                            entity_info[canonical2]['author_id'] = info2['author_id']
                        
                        # 合并
                        new_orgs = info1['organizations'] | info2['organizations']
                        new_collabs = info1['collaborators'] | info2['collaborators']
                        
                        merge_map[eid2] = canonical_id
                        entity_info[canonical_id]['organizations'] = new_orgs
                        entity_info[canonical_id]['collaborators'] = new_collabs
                        processed.add(eid2)
    
    # 规范化合并映射
    for eid in list(merge_map.keys()):
        canonical = merge_map[eid]
        while canonical != merge_map.get(canonical, canonical):
            canonical = merge_map[canonical]
        merge_map[eid] = canonical
    
    print(f"作者实体合并完成，耗时 {time.time() - start_time:.2f} 秒")
    return merge_map, entity_info

def coreference_resolution(df):
    """
    执行完整的共指消解流程
    """
    start_total = time.time()
    
    # 确保所有字符串列都是字符串类型
    df = df.copy()
    df['person1'] = df['person1'].astype(str)
    df['organization1_cleaned'] = df['organization1_cleaned'].astype(str)
    df['person2'] = df['person2'].astype(str)
    df['organization2_cleaned'] = df['organization2_cleaned'].astype(str)
    
    # 验证必要列并获取UT列名
    df, ut_column = validate_required_columns(df)
    
    # 1. 机构共指消解
    df = merge_orgs_in_df(df)
    
    # 2. 构建作者实体网络（优化版）
    entity_info, entity_id_map, id_to_author, id_to_org, author_to_id, org_to_id, ut_author_org = build_author_entity_network_optimized(df, ut_column)
    
    # 3. 合并作者实体（优化版）
    merge_map, entity_info = merge_author_entities_optimized(
        entity_info, id_to_author, id_to_org, common_collab_threshold=1
    )
    
    # 4. 为每个UT和作者实体收集所有机构
    print("收集每个UT和作者实体的所有机构...")
    start_time = time.time()
    
    # 创建UT -> 作者 -> 机构集合的映射
    ut_author_orgs = defaultdict(lambda: defaultdict(set))
    
    # 遍历UT-author_org映射
    for ut, author_orgs in ut_author_org.items():
        for author_org in author_orgs:
            if author_org not in entity_id_map:
                continue
                
            entity_id = entity_id_map[author_org]
            canonical_id = merge_map[entity_id]
            canonical_author_id = entity_info[canonical_id]['author_id']
            canonical_author = id_to_author[canonical_author_id]
            
            # 添加所有机构
            for org_id in entity_info[canonical_id]['organizations']:
                ut_author_orgs[ut][canonical_author].add(id_to_org[org_id])
    
    # 5. 生成结果DataFrame
    print("生成结果...")
    result_rows = []
    
    for ut, authors in ut_author_orgs.items():
        for author, orgs in authors.items():
            result_rows.append({
                ut_column: ut,  # 使用实际的UT列名
                'author': author,
                'organization': ';'.join(sorted(orgs))
            })
    
    result_df = pd.DataFrame(result_rows)
    
    # 按UT和author排序
    if not result_df.empty:
        result_df = result_df.sort_values(by=[ut_column, 'author'])
    
    print(f"结果生成完成，共 {len(result_df)} 条唯一记录，耗时 {time.time() - start_time:.2f} 秒")
    print(f"共指消解总耗时: {time.time() - start_total:.2f} 秒")
    
    return result_df

# 主执行代码
if __name__ == "__main__":
    # 读取Excel文件
    df = pd.read_excel("D:/research/2025/LLM赋能KG/文献数据/wos/数据清洗/all_authers_expanded_institutioncleaner_20260116_country.xlsx")
    
    # 执行共指消解
    result = coreference_resolution(df)
    
    # 保存结果
    output_path = "D:/research/2025/LLM赋能KG/文献数据/wos/数据清洗/all_authers_expanded_institutioncleaner_20260116_country_coref.xlsx"
    result.to_excel(output_path, index=False)
    
    # 查看结果
    print("共指消解完成！结果已保存至:", output_path)
    print("结果示例:")
    print(result.head())
