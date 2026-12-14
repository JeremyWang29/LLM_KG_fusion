"""按来源依次清洗 kw_from_ab_人工标引 → kw_from_ab_人工标引_1 → kw_from_ab_人工标引_new，保留原文件和原字段。

安装依赖：pip install openpyxl lxml
运行：python 11_update_kw_from_ab_人工标引.py
冲突策略：error、first（默认）、last、merge；各来源独立处理。
第一阶段仅使用低频词检查映射，第二阶段仅使用专业术语高频词检查映射。
空 new 保留原短语。完整短语区分大小写，忽略首尾空白。
含分号的 old 按连续短语组合整体匹配，同一位置优先较长组合。
每阶段不递归替换；阶段结束后按分号拆分、去空去重，保留首次顺序。
"""

import argparse
from collections import Counter
from pathlib import Path
import posixpath
from zipfile import ZipFile

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from lxml import etree as ET


LOW_FREQUENCY_SOURCE = (
    '低频词检查，标准：优先进行术语规范化，再依据语义独立性判断是否拆分，'
    '保留具有明确技术意义的低频术语'
)
HIGH_FREQUENCY_SOURCE = (
    '专业术语高频词检查，标准：语义完整性优先，采用最长有效术语匹配，控制术语冗余'
)
STAGES = (('kw_from_ab_人工标引_1', LOW_FREQUENCY_SOURCE), ('kw_from_ab_人工标引_new', HIGH_FREQUENCY_SOURCE))


def split_phrases(value):
    return tuple(part.strip() for part in value.split(';') if part.strip())


def read_mapping(path, policy, source):
    wb = load_workbook(path, read_only=True, data_only=True)
    mapping = {}
    conflicts = set()
    try:
        candidates = [s for s in wb if {'old', 'new', '来源'} <= set(next(s.values, ()))]
        if len(candidates) != 1:
            raise ValueError('映射表必须恰有一个包含 old、new 和 来源 表头的工作表')
        rows = candidates[0].values
        headers = list(next(rows))
        old_col, new_col, source_col = (headers.index(name) for name in ('old', 'new', '来源'))
        for row_number, row in enumerate(rows, 2):
            if row[source_col] != source:
                continue
            old, new = row[old_col], row[new_col]
            if old is None or not str(old).strip():
                continue
            old = '; '.join(split_phrases(str(old)))
            if not old:
                raise ValueError(f'映射表第 {row_number} 行 old 不含有效短语')
            if new is None or not str(new).strip():
                new = old
            else:
                new = str(new).strip()
            if old in mapping and mapping[old] != new:
                conflicts.add(old)
                if policy in ('error', 'first'):
                    continue
                if policy == 'merge':
                    new = '; '.join(dict.fromkeys(
                        p.strip() for p in (mapping[old] + ';' + new).split(';')
                        if p.strip()
                    ))
            mapping[old] = new
        if conflicts and policy == 'error':
            raise ValueError(f'来源 {source!r} 存在冲突映射，请指定 --duplicates first/last/merge：'
                             + repr(sorted(conflicts)))
        if not mapping:
            raise ValueError(f'映射表未找到来源 {source!r} 的有效映射')
        return mapping, conflicts
    finally:
        wb.close()


def compile_mapping(mapping):
    """按首短语索引，避免对每篇文档扫描整张映射表。"""
    rules = {}
    for old, new in mapping.items():
        parts = split_phrases(old)
        rules.setdefault(parts[0], []).append((parts, split_phrases(new), old))
    for candidates in rules.values():
        candidates.sort(key=lambda item: len(item[0]), reverse=True)
    return rules


def transform(value, rules, hits):
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f'kw_from_ab_人工标引 含非文本值：{value!r}')
    parts = split_phrases(value)
    result = []
    index = 0
    while index < len(parts):
        for old_parts, new_parts, key in rules.get(parts[index], ()):
            if parts[index:index + len(old_parts)] == old_parts:
                hits[key] += 1
                result.extend(new_parts)
                index += len(old_parts)
                break
        else:
            result.append(parts[index])
            index += 1
    # new 不参与当前阶段的二次匹配；下一阶段会接收全部输出。
    return '; '.join(dict.fromkeys(result))


def main():
    # 脚本位于 wos/code，数据位于 wos/数据清洗
    base = Path(__file__).resolve().parent.parent / "数据清洗"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=base / "wos_origin_20260303_kwfromab_v2_clean_update20261021_kw_v2_two_stage.xlsx",
    )
    parser.add_argument(
        "--mapping",
        type=Path,
        default=base / "清洗对应表20261104.xlsx",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--duplicates",
        choices=["error", "first", "last", "merge"],
        default="first",
    )
    args = parser.parse_args()
    
    output = args.output or args.source.with_name(args.source.stem + '_kw_from_ab_人工标引_two_stage.xlsx')
    if output.resolve() in (args.source.resolve(), args.mapping.resolve()):
        raise ValueError('输出路径不能覆盖源文件或映射表')
    if output.exists():
        raise FileExistsError(f'输出已存在：{output}')
    stages = []
    for column, source in STAGES:
        mapping, conflicts = read_mapping(args.mapping, args.duplicates, source)
        stages.append({'column': column, 'mapping': mapping, 'conflicts': conflicts,
                       'rules': compile_mapping(mapping), 'hits': Counter(), 'changed': 0})
    wb = load_workbook(args.source, read_only=True)
    sheets = [s for s in wb if 'kw_from_ab_人工标引' in next(s.values, ())]
    if not sheets:
        raise ValueError('未找到 kw_from_ab_人工标引 字段')
    changed = total = 0
    checks = []
    patches = {}
    ns = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    tag = '{' + ns['s'] + '}'
    archive = ZipFile(args.source)
    book = ET.fromstring(archive.read('xl/workbook.xml'))
    rels = ET.fromstring(archive.read('xl/_rels/workbook.xml.rels'))
    targets = {r.get('Id'): r.get('Target') for r in rels}
    paths = {}
    for sheet in book.find(tag + 'sheets'):
        rid = sheet.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')
        target = targets[rid]
        paths[sheet.get('name')] = target.lstrip('/') if target.startswith('/') else posixpath.normpath('xl/' + target)
    for ws in sheets:
        headers = [c.value for c in ws[1]]
        if headers.count('kw_from_ab_人工标引') != 1 or any(stage['column'] in headers for stage in stages):
            raise ValueError(f'{ws.title}: kw_from_ab_人工标引 重复或 kw_from_ab_人工标引_1/kw_from_ab_人工标引_new 已存在')
        source_col = headers.index('kw_from_ab_人工标引') + 1
        target_col = ws.max_column + 1
        expected_columns = [[] for _ in stages]
        for row in ws.iter_rows(min_row=2, min_col=source_col, max_col=source_col, values_only=True):
            source = row[0]
            value = source
            for stage, expected in zip(stages, expected_columns):
                previous = value
                value = transform(previous, stage['rules'], stage['hits'])
                expected.append(value)
                stage['changed'] += value != previous
            changed += value != source
            total += 1
        for offset, expected in enumerate(expected_columns):
            checks.append((ws.title, target_col + offset, expected))
        path = paths[ws.title]
        tree = ET.fromstring(archive.read(path))
        data = tree.find(tag + 'sheetData')
        rows = {int(r.get('r')): r for r in data}
        for offset, (stage, expected) in enumerate(zip(stages, expected_columns)):
            for row_number, value in enumerate([stage['column']] + expected, 1):
                row = rows.get(row_number)
                if row is None:
                    row = ET.Element(tag + 'row', r=str(row_number))
                    position = next((i for i, existing in enumerate(data)
                                     if int(existing.get('r')) > row_number), len(data))
                    data.insert(position, row)
                    rows[row_number] = row
                cell = ET.SubElement(row, tag + 'c', r=f'{get_column_letter(target_col + offset)}{row_number}')
                old = row.find(f"s:c[@r='{get_column_letter(source_col)}{row_number}']", ns)
                if old is not None and old.get('s') is not None:
                    cell.set('s', old.get('s'))
                if value is not None:
                    cell.set('t', 'inlineStr')
                    text = ET.SubElement(ET.SubElement(cell, tag + 'is'), tag + 't')
                    text.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
                    text.text = value
                if row.get('spans'):
                    row.set('spans', f'1:{target_col + len(stages) - 1}')
        dimension = tree.find(tag + 'dimension')
        if dimension is not None:
            dimension.set('ref', f'A1:{get_column_letter(target_col + len(stages) - 1)}{ws.max_row}')
        patches[path] = ET.tostring(tree, xml_declaration=True, encoding='UTF-8', standalone=True)
    with ZipFile(output, 'w') as result:
        for info in archive.infolist():
            result.writestr(info, patches.get(info.filename, archive.read(info.filename)))
    archive.close()
    wb.close()
    with ZipFile(args.source) as before, ZipFile(output) as after:
        assert before.namelist() == after.namelist()
        for name in before.namelist():
            if name not in patches:
                assert before.read(name) == after.read(name), f'原始文件组件变化：{name}'
    # 重读落盘文件，逐行验证输出；逐单元格验证原数据值未变。
    saved = load_workbook(output, read_only=True)
    original = load_workbook(args.source, read_only=True)
    try:
        assert original.sheetnames == saved.sheetnames
        for name, col, expected in checks:
            actual = [r[0] for r in saved[name].iter_rows(min_row=2, min_col=col, max_col=col, values_only=True)]
            assert actual == expected, f'{name}: 输出校验失败'
            for value in actual:
                if value:
                    phrases = [part.strip() for part in value.split(';')]
                    assert all(phrases) and len(phrases) == len(set(phrases)), f'{name}: 存在重复或空短语'
        for old_ws in original:
            new_ws = saved[old_ws.title]
            assert old_ws.max_row == new_ws.max_row
            for old_row, new_row in zip(old_ws.values, new_ws.iter_rows(max_col=old_ws.max_column, values_only=True)):
                assert old_row == new_row, f'{old_ws.title}: 原数据发生变化'
    finally:
        original.close()
        saved.close()
    print(f'输出：{output}')
    print(f'记录数：{total}；最终更新记录数：{changed}；冲突策略：{args.duplicates}')
    for stage in stages:
        print(f"{stage['column']}：更新记录数 {stage['changed']}；"
              f"命中映射次数 {sum(stage['hits'].values())}；"
              f"唯一映射数 {len(stage['mapping'])}；冲突 old 数 {len(stage['conflicts'])}")
    print('已重读并逐行验证两个新字段，原有单元格值全部保持一致。')


if __name__ == '__main__':
    main()
