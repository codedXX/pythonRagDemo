"""将文档切成供生成使用的父块，以及供检索使用的子块。

子块较短，一个向量能更准确地代表匹配的内容。命中子块后通过父块标识取回完整上下文。先按标题分组；整组不超过父块上限时直接合并，超过上限时统一按语义窗口计算相邻余弦距离并递归切出话题完整的父块，同时保护代码块和表格。"""

from __future__ import annotations  # 延后解析类型注解，允许引用尚未定义的类型。

import hashlib  # 引入摘要计算模块。
import re  # 引入正则表达式模块。
from collections.abc import Sequence  # 引入只读序列类型注解。
from dataclasses import dataclass, field  # 从 dataclasses 引入本模块使用的类型和工具。

from rag_demo.config import ChunkingSettings  # 从 rag_demo.config 导入切块配置。
from rag_demo.parsers.base import ParsedDocument, SegmentKind, StructuralSegment  # 从 rag_demo.parsers.base 引入本模块使用的类型和工具。

_SENTENCE_SPLIT = re.compile(r"(?<=[。！？!?；;])|(?<=[.])\s+(?=[A-Za-z\u4e00-\u9fff])")  # 编译分句规则，支持中英文句末标点且不拆断小数。
_FENCE_START = re.compile(r"^\s*(`{3,}|~{3,})")  # 识别围栏代码块的起始标记。
_TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$|^\s*\|\s*:?-{3,}:?\s*\|\s*$")  # 识别管道表格的分隔行。
_SENTENCE_ENDINGS = ".!?。！？；;…"  # 定义自然句末标点集合。


@dataclass(slots=True)  # 根据字段声明生成数据类的初始化和比较方法。
class Parent:  # 提供给语言模型的完整上下文块。
    """提供给语言模型的完整上下文块。"""

    parent_id: str  # 声明所属父块标识字段。
    doc_id: str  # 声明文档标识字段。
    text: str  # 声明文本字段。
    breadcrumb: str  # 声明标题路径字段。
    page_start: int  # 声明起始页字段。
    source_name: str  # 声明来源文件名字段。
    index: int  # 声明索引字段。


@dataclass(slots=True)  # 根据字段声明生成数据类的初始化和比较方法。
class Child:  # 建立向量并参与检索的子块。
    """建立向量并参与检索的子块。"""

    id: str  # 声明标识字段。
    doc_id: str  # 声明文档标识字段。
    parent_id: str  # 声明所属父块标识字段。
    child_idx: int  # 声明子块序号字段。
    text: str  # 声明文本字段。
    breadcrumb: str  # 声明标题路径字段。
    page: int  # 声明页码字段。
    source_name: str  # 声明来源文件名字段。


@dataclass(slots=True)  # 根据字段声明生成数据类的初始化和比较方法。
class ChunkSet:  # 保存单份文档切分得到的父块和子块。
    """保存单份文档切分得到的父块和子块。"""

    doc_id: str  # 声明文档标识字段。
    source_name: str  # 声明来源文件名字段。
    parents: list[Parent] = field(default_factory=list)  # 设置父块列表字段的默认值。
    children: list[Child] = field(default_factory=list)  # 设置子块列表字段的默认值。

    @property  # 允许调用方像读取属性一样取得计算结果。
    def char_count(self) -> int:  # 定义字符数的处理逻辑。
        return sum(len(parent.text) for parent in self.parents)  # 对父块正文的长度求和，避免重复计算重叠子块。


@dataclass(slots=True)  # 用固定槽位保存组内切分单元及其来源属性。
class _Unit:  # 表示参与语义距离计算或结构打包的原子文本单元。
    text: str  # 保存单元正文内容。
    page: int  # 保存该单元对应的来源页码。
    protected: bool = False  # 标记是否为受保护的代码块或表格块。
    is_heading: bool = False  # 标记是否为标题单元，避免被切分成纯标题父块。
    join_before: str = "\n\n"  # 记录与前一个单元拼接时的分隔符，空串表示行内自适应拼接。


@dataclass(slots=True)  # 用固定槽位保存组装后的父块草稿及页码区间映射。
class _ParentDraft:  # 保存尚未编号的父块正文、来源信息与字符页码区间。
    text: str  # 保存组装后的父块正文。
    breadcrumb: str  # 保存所属章节标题路径。
    page_start: int  # 保存父块实际覆盖的首个有效页码。
    spans: list[tuple[int, int, int]]  # 按字符起止偏移记录每段内容对应的页码。


@dataclass(slots=True)  # 用固定槽位记录句子在父块中的字符起止范围。
class _TextSpan:  # 表示父块中可作为子块打包粒度的片段范围。
    start: int  # 记录片段在父块正文中的起始下标。
    end: int  # 记录片段在父块正文中的结束下标。


class Chunker:  # 先按文档结构与语义边界生成父块，再把父块切成可检索的子块。
    """先按文档结构与语义边界生成父块，再把父块切成可检索的子块。"""

    def __init__(self, settings: ChunkingSettings, embedder=None) -> None:  # 保存实例所需的配置和依赖。
        self._settings = settings  # 保存分块参数配置。
        self._embedder = embedder  # 保存按需注入的向量服务。

    # 文档切分入口。

    def chunk(self, document: ParsedDocument, doc_id: str) -> ChunkSet:  # 生成文档的父块、子块及其对应关系。
        """生成文档的父块、子块及其对应关系。"""
        result = ChunkSet(doc_id=doc_id, source_name=document.name)  # 用文档标识和文件名初始化分块结果。
        groups = self._group_segments(document.segments)  # 按照标题及其路径将结构片段分组。

        parent_index = 0  # 将父块序号初始化为零。
        for group in groups:  # 遍历分组列表，逐组生成父块与子块。
            for draft in self._split_group_to_parents(group):  # 逐个取得包含正文与页码映射的父块草稿。
                parent_id = f"{doc_id}_p{parent_index}"  # 文档标识与父块序号共同构成稳定主键。
                result.parents.append(  # 将生成的父块加入结果列表。
                    Parent(  # 将正文和来源信息封装为父块。
                        parent_id=parent_id,  # 传入所属父块标识参数。
                        doc_id=doc_id,  # 传入文档标识参数。
                        text=draft.text,  # 传入父块正文。
                        breadcrumb=draft.breadcrumb,  # 传入标题路径参数。
                        page_start=draft.page_start,  # 传入该父块实际起始页码。
                        source_name=document.name,  # 传入来源文件名参数。
                        index=parent_index,  # 保存父块在文档中的顺序。
                    )  # 结束父块构造。
                )  # 结束父块追加。
                for child_idx, (child_text, child_offset) in enumerate(  # 为当前父块的子块从零开始编号并保留起始偏移。
                    self._split_parent_to_children_with_offsets(draft.text)  # 按句边界与句级重叠切分父块。
                ):  # 进入子块组装循环。
                    child_page = _page_for_offset(draft.spans, child_offset, draft.page_start)  # 按子块起始偏移映射真实页码。
                    result.children.append(  # 将生成的子块加入结果列表。
                        Child(  # 将命中文本及其所属父块封装为子块。
                            id=f"{parent_id}_c{child_idx}",  # 把父块标识和子块序号组合为子块主键。
                            doc_id=doc_id,  # 传入文档标识参数。
                            parent_id=parent_id,  # 传入所属父块标识参数。
                            child_idx=child_idx,  # 传入子块序号参数。
                            text=child_text,  # 传入子块正文。
                            breadcrumb=draft.breadcrumb,  # 传入标题路径参数。
                            page=child_page,  # 传入该子块对应的真实页码。
                            source_name=document.name,  # 传入来源文件名参数。
                        )  # 结束子块构造。
                    )  # 结束子块追加。
                parent_index += 1  # 处理完该父块后递增序号。

        return result  # 返回完整分块结果。

    # 按标题分组。

    def _group_segments(  # 将同一标题下的片段归为一组，并过滤无正文的纯标题孤立组。
        self, segments: list[StructuralSegment]  # 接收解析得到的有序结构片段列表。
    ) -> list[list[StructuralSegment]]:  # 返回过滤后的分组列表。
        """将同一标题下的片段归为一组，过滤无正文的纯标题孤立组。"""
        groups: list[list[StructuralSegment]] = []  # 初始化分组列表为空列表。
        current: list[StructuralSegment] = []  # 初始化当前收集中的分组。

        for segment in segments:  # 遍历结构片段列表，逐项归组。
            if segment.kind is SegmentKind.HEADING:  # 遇到标题时结束上一组并开启新组。
                if current:  # 上一组非空时准备收尾。
                    groups.append(current)  # 将上一组加入分组列表。
                current = [segment]  # 从当前标题开始收集新一组内容。
                continue  # 继续处理下一个片段。
            if not current:  # 当前尚无进行中的分组时直接建组。
                current = [segment]  # 以当前正文片段作为新组起点。
                continue  # 继续处理下一个片段。
            previous_path = current[-1].heading_path  # 取得当前组最后一个片段的标题路径。
            if segment.heading_path != previous_path and segment.heading_path:  # 标题路径切换为新非空路径时另起一组。
                groups.append(current)  # 保存已完成的前一组。
                current = [segment]  # 以新路径片段开始下一组。
            else:  # 标题路径一致时归入当前组。
                current.append(segment)  # 将片段追加到当前组。

        if current:  # 循环结束后收录最后一个分组。
            groups.append(current)  # 将末组加入分组列表。

        has_body = any(segment.kind is not SegmentKind.HEADING for segment in segments)  # 检查文档是否包含正文片段。
        if has_body:  # 文档含正文时丢弃仅由标题组成的孤立组。
            return [group for group in groups if any(segment.kind is not SegmentKind.HEADING for segment in group)]  # 只保留含正文内容的分组。
        return groups  # 全文仅含标题时保留原分组。

    # 生成父块。

    def _split_group_to_parents(  # 将同组片段按结构或语义切分为带页码映射的父块草稿。
        self, group: list[StructuralSegment]  # 接收属于同一章节或无标题文档的片段组。
    ) -> list[_ParentDraft]:  # 返回切分后的父块草稿列表。
        """整组不超父块上限时直接合并；超限时统一走语义窗口切分，失败或关闭时回退结构切分。"""
        if not group:  # 空分组不产生父块。
            return []  # 返回空列表。

        max_chars = self._settings.parent_max_chars  # 读取父块字符硬上限。
        target = min(self._settings.parent_target_chars, max_chars)  # 计算不超过硬上限的目标长度。
        breadcrumb = " > ".join(  # 用层级分隔符拼接组内的标题路径。
            next(  # 采用组内第一个非空标题路径。
                (segment.heading_path for segment in group if segment.heading_path),  # 查找带标题路径的片段。
                (),  # 无标题路径时使用空元组。
            )  # 结束路径查找。
        )  # 完成面包屑路径拼接。

        raw_units = [  # 提取组内非空片段作为整体长度检查的原始单元。
            _Unit(  # 为每个非空片段构造原始单元。
                text=segment.text.strip(),  # 清理片段首尾空白。
                page=segment.page,  # 保留该片段的真实页码。
                protected=_is_protected_block(segment.text.strip()),  # 标记围栏代码或管道表格。
                is_heading=segment.kind is SegmentKind.HEADING,  # 标记标题片段。
                join_before="\n\n",  # 原始片段之间保留空行分隔。
            )  # 结束单元构造。
            for segment in group  # 遍历组内所有结构片段。
            if segment.text.strip()  # 忽略纯空白片段。
        ]  # 完成原始单元收集。
        if not raw_units:  # 全部片段为空白时不产出父块。
            return []  # 返回空列表。

        whole_text, whole_spans = _join_units(raw_units)  # 拼接整组正文并计算每段对应的页码区间。
        if len(whole_text) <= max_chars:  # 整组不超过父块上限时直接作为一个父块，跳过向量调用。
            return [_assemble_parent(raw_units, breadcrumb, whole_text, whole_spans)]  # 返回单个完整父块草稿。

        if self._settings.semantic_enabled and self._embedder is not None:  # 开启语义切分且注入了向量服务时执行组级语义切分。
            window_chars = min(self._settings.semantic_window_chars, max(1, max_chars // 4))  # 将语义窗口约束在父块上限的四分之一以内。
            semantic_units = self._build_units(group, max_chars=max_chars, window_chars=window_chars)  # 按窗口与结构保护规则构造语义单元。
            if len(semantic_units) >= 2:  # 至少有两个单元时才能计算相邻语义距离。
                semantic_groups = self._split_units_semantically(semantic_units, max_chars)  # 一次批量算向量并递归切出语义父块。
                if semantic_groups:  # 语义切分成功产出结果时直接组装父块。
                    return [_assemble_parent(units, breadcrumb) for units in semantic_groups]  # 将每组语义单元转为父块草稿。

        structural_units = self._build_units(group, max_chars=max_chars, window_chars=None)  # 回退结构切分时保持正常段落完整。
        packed_groups = self._pack_units_structurally(structural_units, target=target, max_chars=max_chars)  # 按结构边界与目标长度打包父块。
        return [_assemble_parent(units, breadcrumb) for units in packed_groups]  # 将每组结构单元转为父块草稿。

    def _build_units(  # 将结构片段组拆为语义窗口单元或结构打包单元。
        self,  # 通过实例读取切分配置。
        group: Sequence[StructuralSegment],  # 接收待处理的片段序列。
        *,  # 强制后续参数以关键字传递。
        max_chars: int,  # 接收单个单元允许的最大字符数。
        window_chars: int | None,  # 传入语义窗口目标长度；结构回退模式传 None。
    ) -> list[_Unit]:  # 返回带页码与连接符信息的单元列表。
        """保护围栏代码与管道表格不被分句，对普通正文按窗口或上限切出原子单元。"""
        units: list[_Unit] = []  # 初始化输出单元列表。
        for segment in group:  # 按原文顺序遍历组内片段。
            text = segment.text.strip()  # 清理当前片段首尾空白。
            if not text:  # 跳过空白片段。
                continue  # 继续下一片段。
            page = segment.page  # 读取当前片段的来源页码。
            if segment.kind is SegmentKind.HEADING:  # 标题片段单独作为带标题标记的单元。
                units.extend(_split_heading_or_protected(text, page=page, max_chars=max_chars, is_heading=True))  # 保留标题并在极端超长时按行切分。
                continue  # 继续下一片段。
            if _is_protected_block(text):  # 围栏代码块与管道表格按结构保护，不走句号分句。
                units.extend(_split_heading_or_protected(text, page=page, max_chars=max_chars, is_heading=False))  # 整体保留或超限时按行拆分。
                continue  # 继续下一片段。
            units.extend(_split_prose_to_units(text, page=page, max_chars=max_chars, window_chars=window_chars))  # 对普通正文按段落和句子构造单元。
        return units  # 返回有序单元列表。

    def _split_units_semantically(self, units: list[_Unit], max_chars: int) -> list[list[_Unit]]:  # 批量计算单元向量并按语义距离递归切分父块。
        """一次批量向量化后，先在显著话题跃迁处初切，再对超限区间按最大距离递归二分并合并短块。"""
        try:  # 捕获向量服务调用过程中可能发生的异常。
            vectors = self._embedder.embed_texts([unit.text for unit in units])  # 批量获取所有语义单元的向量表示。
        except Exception:  # 向量服务失败时通知调用方回退结构切分。
            return []  # 返回空列表以触发结构回退。

        if len(vectors) != len(units):  # 返回向量数与请求单元数不一致时放弃语义结果。
            return []  # 返回空列表以触发结构回退。

        distances = [  # 计算每对相邻单元之间的余弦距离。
            1.0 - _cosine(left, right)  # 用一减余弦相似度衡量话题变化幅度。
            for left, right in zip(vectors, vectors[1:], strict=False)  # 配对所有相邻向量。
        ]  # 完成相邻距离序列计算。
        if not distances:  # 缺少相邻距离时无法进行语义切分。
            return []  # 返回空列表。

        intervals = self._initial_topic_intervals(units, distances)  # 根据距离分位数划出初步话题区间。
        bounded_groups: list[list[_Unit]] = []  # 收集所有满足父块上限的单元分组。
        for start, end in intervals:  # 遍历每个初步话题区间。
            bounded_groups.extend(_recursive_split_interval(units, distances, start, end, max_chars))  # 超限时复用已有距离递归二分。

        return _merge_short_unit_groups(bounded_groups, max_chars)  # 双向合并过短碎片并保证严格不超过上限。

    def _initial_topic_intervals(  # 根据距离分布找出显著话题切点，跳过全等距离与纯标题前缀。
        self, units: Sequence[_Unit], distances: Sequence[float]  # 接收语义单元序列及相邻距离序列。
    ) -> list[tuple[int, int]]:  # 返回左闭右开的单元区间列表。
        if max(distances) <= min(distances):  # 所有相邻距离相等时不按百分位强行切碎。
            return [(0, len(units))]  # 交由后续按上限递归二分。

        threshold = _percentile(list(distances), self._settings.semantic_break_percentile)  # 按配置分位数计算话题切分门槛。
        intervals: list[tuple[int, int]] = []  # 初始化话题区间列表。
        start = 0  # 记录当前区间的起始单元下标。
        for index, distance in enumerate(distances):  # 遍历每个相邻边界的距离。
            cut = index + 1  # 计算对应的右侧单元起始下标。
            if distance >= threshold and distance > 0.0:  # 仅在高于门槛且存在正向语义差异处切分。
                if all(unit.is_heading for unit in units[start:cut]):  # 避免把纯标题前缀单独切成一个父块。
                    continue  # 跳过该切点，让标题继续附着于后续正文。
                intervals.append((start, cut))  # 收录当前话题区间。
                start = cut  # 将下一区间起点移到切点位置。
        intervals.append((start, len(units)))  # 收录最后一个话题区间。
        return intervals  # 返回全部初步话题区间。

    def _pack_units_structurally(  # 在未启用或回退语义切分时，按目标长度和硬上限打包单元。
        self, units: Sequence[_Unit], *, target: int, max_chars: int  # 接收单元序列、目标长度与上限。
    ) -> list[list[_Unit]]:  # 返回打包后的单元分组列表。
        groups: list[list[_Unit]] = []  # 初始化已打包的父块单元列表。
        buffer: list[_Unit] = []  # 初始化当前缓冲中的单元列表。
        for unit in units:  # 依次装入每个单元。
            if buffer and len(_join_units([*buffer, unit])[0]) > max_chars:  # 加入新单元会超过硬上限时先写出当前缓冲。
                groups.append(buffer)  # 保存已满的当前缓冲。
                buffer = []  # 清空缓冲准备下一父块。
            buffer.append(unit)  # 将当前单元加入缓冲。
            if len(_join_units(buffer)[0]) >= target and not all(item.is_heading for item in buffer):  # 达到目标长度且不全为标题时写出父块。
                groups.append(buffer)  # 保存达到目标长度的父块。
                buffer = []  # 重置缓冲。
        if buffer:  # 处理循环结束后的剩余单元。
            groups.append(buffer)  # 将末尾缓冲加入父块列表。
        return _merge_short_unit_groups(groups, max_chars)  # 合并末尾极短碎片并保持长度合规。

    # 生成子块。

    def _split_parent_to_children(self, parent_text: str) -> list[str]:  # 仅返回子块正文列表，兼容直接调用习惯。
        """将父块切为按句边界对齐并带重叠的子块正文列表。"""
        return [text for text, _ in self._split_parent_to_children_with_offsets(parent_text)]  # 去掉偏移后返回纯文本列表。

    def _split_parent_to_children_with_offsets(self, parent_text: str) -> list[tuple[str, int]]:  # 将父块切为带起始偏移的子块列表。
        """按完整句子打包父块并以完整句子做重叠；单句超长时回退到词或字符边界切分。"""
        target = self._settings.child_target_chars  # 读取子块目标字符数。
        overlap = self._settings.child_overlap_chars  # 读取相邻子块重叠字符数。
        stripped = parent_text.strip()  # 清理父块首尾空白。
        if len(stripped) <= target:  # 父块本身不超过子块目标长度时直接作为单子块。
            offset = parent_text.find(stripped)  # 定位清理后正文在父块中的起点。
            return [(stripped, max(0, offset))]  # 返回单个子块及其起始偏移。

        spans = _sentence_spans(parent_text)  # 将父块拆为保留原偏移的句子片段列表。
        children: list[tuple[str, int]] = []  # 初始化子块及偏移结果列表。
        index = 0  # 从第一个句子片段开始打包。
        total = len(spans)  # 记录句子片段总数。
        while index < total:  # 顺序遍历所有句子片段直到全部覆盖。
            first = spans[index]  # 取出当前子块的首句范围。
            first_text = parent_text[first.start : first.end].strip()  # 提取首句正文。
            if len(first_text) > target:  # 单句本身超过子块目标长度时对该句做边界回退切分。
                children.extend(_split_long_span(parent_text, first.start, first.end, target=target, overlap=overlap))  # 收集该超长句产生的子块。
                index += 1  # 前进到下一句。
                continue  # 继续下一轮打包。

            end_index = index + 1  # 至少包含当前首句。
            while end_index < total:  # 尽量继续装入后续完整句子直到触达目标长度。
                candidate = parent_text[first.start : spans[end_index].end].strip()  # 计算纳入下一句后的子块正文。
                if len(candidate) <= target:  # 未超目标长度时纳入该句。
                    end_index += 1  # 扩展当前子块结束下标。
                else:  # 纳入下一句会超长时停止扩展。
                    break  # 结束当前子块的装句循环。

            piece = parent_text[first.start : spans[end_index - 1].end].strip()  # 截取当前子块的完整句组合。
            if piece:  # 非空片段写入结果列表。
                children.append((piece, first.start))  # 同时记录子块正文与在父块中的起始偏移。
            if end_index >= total:  # 已到达父块末尾时结束切分。
                break  # 跳出主循环。

            next_index = end_index  # 默认从下一句无重叠起步。
            if overlap > 0:  # 配置了正重叠量时向前挑选完整重叠句。
                candidate_index = end_index - 1  # 从当前子块最后一句开始回溯。
                while candidate_index > index:  # 确保下一子块起点严格前进，避免死循环。
                    overlap_len = spans[end_index - 1].end - spans[candidate_index].start  # 计算拟重叠区间的字符长度。
                    if overlap_len <= overlap:  # 重叠长度在配置范围内时采纳该句起点。
                        next_index = candidate_index  # 更新下一子块起始句下标。
                        candidate_index -= 1  # 继续尝试往前多带一句。
                    else:  # 超出重叠预算时停止回溯。
                        break  # 结束重叠句回溯循环。
                if next_index == end_index and end_index - index > 1:  # 末句略超重叠预算但子块含多句时尝试保留单句重叠。
                    tail_start = spans[end_index - 1].start  # 取得末句起点。
                    if len(parent_text[tail_start : spans[end_index].end].strip()) <= target:  # 确认与新句合并后不超目标长度且能前进。
                        next_index = end_index - 1  # 以最后一句作为下一子块的完整句重叠起点。
                if next_index < end_index and len(parent_text[spans[next_index].start : spans[end_index].end].strip()) > target:  # 若重叠句加新句超长则避免重复空转。
                    next_index = end_index  # 回退为直接从新句开始。
            index = next_index  # 更新下一轮子块的起始句下标。

        return children  # 返回所有子块及其起始偏移。


def _is_protected_block(text: str) -> bool:  # 判断片段是否为围栏代码块或管道表格。
    lines = text.splitlines()  # 按行拆分片段正文。
    if not lines:  # 空文本不视为受保护结构块。
        return False  # 返回假。
    if _FENCE_START.match(lines[0]):  # 首行以反引号或波浪号围栏开头时判定为代码块。
        return True  # 返回真。
    if len(lines) >= 2 and "|" in lines[0] and _TABLE_SEPARATOR.match(lines[1]):  # 首行含竖线且次行为表头分隔线时判定为管道表格。
        return True  # 返回真。
    return False  # 其余内容按普通正文处理。


def _split_heading_or_protected(  # 保留受保护结构块或标题，仅在单块超硬上限时按行切分。
    text: str, *, page: int, max_chars: int, is_heading: bool  # 接收文本、页码、上限与标题标记。
) -> list[_Unit]:  # 返回受保护单元列表。
    if len(text) <= max_chars:  # 不超过硬上限时整块保留。
        return [_Unit(text=text, page=page, protected=True, is_heading=is_heading, join_before="\n\n")]  # 返回单个整体单元。

    units: list[_Unit] = []  # 初始化按行切分后的单元列表。
    buffer: list[str] = []  # 缓存当前待输出的若干行。
    buffer_len = 0  # 记录当前缓存拼接后的字符数。
    for line in text.splitlines():  # 按行遍历超长受保护块。
        if len(line) > max_chars:  # 单行本身超限时按空白或长度切开。
            if buffer:  # 先输出已有缓存行。
                units.append(_Unit(text="\n".join(buffer), page=page, protected=True, is_heading=is_heading, join_before="\n\n" if not units else "\n"))  # 保存已缓存的行块。
                buffer, buffer_len = [], 0  # 重置行缓存。
            for piece in _hard_split(line, max_chars):  # 将超长单行切分为合规片段。
                units.append(_Unit(text=piece, page=page, protected=True, is_heading=is_heading, join_before="\n\n" if not units else "\n"))  # 追加切分后的片段。
            continue  # 继续处理下一行。
        projected = buffer_len + (1 if buffer else 0) + len(line)  # 计算加入当前行和换行符后的长度。
        if projected > max_chars and buffer:  # 超限时先输出当前缓存。
            units.append(_Unit(text="\n".join(buffer), page=page, protected=True, is_heading=is_heading, join_before="\n\n" if not units else "\n"))  # 保存已满行块。
            buffer, buffer_len = [], 0  # 清空行缓存。
        buffer.append(line)  # 将当前行加入缓存。
        buffer_len += (1 if len(buffer) > 1 else 0) + len(line)  # 累计行长度与换行符长度。
    if buffer:  # 输出末尾剩余缓存行。
        units.append(_Unit(text="\n".join(buffer), page=page, protected=True, is_heading=is_heading, join_before="\n\n" if not units else "\n"))  # 保存末尾行块。
    return units  # 返回切分后的受保护单元列表。


def _split_prose_to_units(  # 将普通正文片段拆为段落单元或句窗口单元。
    text: str, *, page: int, max_chars: int, window_chars: int | None  # 接收正文、页码、上限与可选窗口大小。
) -> list[_Unit]:  # 返回正文单元列表。
    paragraphs = [paragraph.strip() for paragraph in re.split(r"\n\s*\n", text) if paragraph.strip()]  # 先按空行拆出自然段落。
    units: list[_Unit] = []  # 初始化输出单元列表。
    for paragraph in paragraphs:  # 逐段处理普通正文。
        if window_chars is None and len(paragraph) <= max_chars:  # 结构回退模式下不拆分未超限的自然段。
            units.append(_Unit(text=paragraph, page=page, protected=False, is_heading=False, join_before="\n\n"))  # 整段保留为一个单元。
            continue  # 继续处理下一自然段。

        sentences = _split_sentences(paragraph)  # 按中英文句末标点将段落分为句子。
        limit = window_chars if window_chars is not None else max_chars  # 语义模式按窗口打包，结构模式按父块上限打包。
        para_units = _pack_sentences_to_units(sentences, page=page, limit=limit, max_chars=max_chars)  # 把句子组装为带段内连接符的单元。
        units.extend(para_units)  # 合并当前段落产出的单元。
    return units  # 返回全部正文单元。


def _pack_sentences_to_units(  # 将同一段落的句子按目标窗口长度聚合成单元。
    sentences: Sequence[str], *, page: int, limit: int, max_chars: int  # 接收句子列表、页码、窗口上限与硬上限。
) -> list[_Unit]:  # 返回同段落内的单元序列。
    units: list[_Unit] = []  # 初始化当前段落的单元列表。
    buffer = ""  # 缓存当前正在聚合的窗口正文。
    for sentence in sentences:  # 顺序遍历段落中的每个句子。
        if len(sentence) > max_chars:  # 单个句子本身超过硬上限时单独切分。
            if buffer:  # 先提交已有窗口缓存。
                units.append(_Unit(text=buffer, page=page, join_before="\n\n" if not units else ""))  # 首单元保留段间空行，其余行内衔接。
                buffer = ""  # 清空窗口缓存。
            for piece in _hard_split(sentence, max_chars):  # 将超长单句按空白或长度切开。
                units.append(_Unit(text=piece, page=page, join_before="\n\n" if not units else ""))  # 保存切分片段。
            continue  # 继续下一句。

        if not buffer:  # 当前窗口为空时直接装入首句。
            buffer = sentence  # 初始化窗口正文。
            continue  # 继续下一句。

        joined = _join_inline(buffer, sentence)  # 按中英文边界规则试拼下一句。
        if len(joined) <= limit:  # 拼接后仍在窗口上限内则继续合并。
            buffer = joined  # 更新窗口正文。
        else:  # 超出窗口上限时提交旧窗口并开启新窗口。
            units.append(_Unit(text=buffer, page=page, join_before="\n\n" if not units else ""))  # 提交已聚合的窗口单元。
            buffer = sentence  # 以当前句开启下一个窗口。

    if buffer:  # 提交段落末尾剩余窗口。
        units.append(_Unit(text=buffer, page=page, join_before="\n\n" if not units else ""))  # 保存末窗口单元。
    return units  # 返回当前段落的全部单元。


def _recursive_split_interval(  # 对超限单元区间复用相邻距离递归二分，直到全部合规。
    units: Sequence[_Unit],  # 接收完整单元列表。
    distances: Sequence[float],  # 接收预计算的相邻余弦距离数组。
    start: int,  # 接收当前区间起始下标（含）。
    end: int,  # 接收当前区间结束下标（不含）。
    max_chars: int,  # 接收父块字符上限。
) -> list[list[_Unit]]:  # 返回切分后均不超过上限的单元分组。
    chunk = list(units[start:end])  # 截取当前区间对应的单元列表。
    joined_text, _ = _join_units(chunk)  # 计算当前区间拼接后的真实正文。
    if len(joined_text) <= max_chars or end - start <= 1:  # 已符合上限或无法再细分时直接返回。
        return [chunk]  # 返回当前单组。

    half_len = len(joined_text) / 2.0  # 计算区间中点长度用于距离相同时的均衡选择。
    valid_cuts = [  # 优先筛选不会制造纯标题孤立左块的候选切点。
        cut  # 收集候选切点下标。
        for cut in range(start + 1, end)  # 遍历区间内所有内部切点。
        if not all(unit.is_heading for unit in units[start:cut])  # 排除左侧全为标题的切点。
    ]  # 完成候选切点筛选。
    candidates = valid_cuts or list(range(start + 1, end))  # 若全为标题则退回全部内部切点。

    best_cut = candidates[0]  # 初始化最佳切点为首个候选。
    best_key = (float("-inf"), float("-inf"))  # 初始化排序键（最大距离优先，其次最接近中点）。
    for cut in candidates:  # 评估每个候选切点的语义距离与长度均衡度。
        left_len = len(_join_units(units[start:cut])[0])  # 计算切分后左侧片段的真实字符数。
        key = (distances[cut - 1], -abs(left_len - half_len))  # 组合余弦距离与中点偏差负值。
        if key > best_key:  # 找到更优切点时更新最佳记录。
            best_key = key  # 更新最佳排序键。
            best_cut = cut  # 更新最佳切点下标。

    left_groups = _recursive_split_interval(units, distances, start, best_cut, max_chars)  # 递归处理左半区间。
    right_groups = _recursive_split_interval(units, distances, best_cut, end, max_chars)  # 递归处理右半区间。
    return left_groups + right_groups  # 按原文顺序合并左右两半结果。


def _merge_short_unit_groups(groups: list[list[_Unit]], max_chars: int) -> list[list[_Unit]]:  # 按真实拼接长度双向合并过短分组，严格遵守上限。
    if not groups:  # 空列表直接返回。
        return []  # 返回空列表。
    minimum = max(80, max_chars // 6)  # 过短阈值取八十字符与上限六分之一中的较大值。
    merged: list[list[_Unit]] = [list(groups[0])]  # 以首组初始化合并结果。
    for group in groups[1:]:  # 第一遍向后合并偏短的前块。
        prev_len = len(_join_units(merged[-1])[0])  # 计算前一块的真实字符长度。
        if prev_len < minimum and len(_join_units([*merged[-1], *group])[0]) <= max_chars:  # 前块偏短且按真实拼接长度不超限时合并。
            merged[-1].extend(group)  # 将当前组并入前一块。
        else:  # 否则保留为独立分组。
            merged.append(list(group))  # 追加为新的分组。
    while len(merged) >= 2:  # 第二遍尝试将末尾极短碎片向前并入上一块。
        tail_len = len(_join_units(merged[-1])[0])  # 计算末尾块的真实字符长度。
        if tail_len < minimum and len(_join_units([*merged[-2], *merged[-1]])[0]) <= max_chars:  # 末尾偏短且合并后不超限时并入前块。
            merged[-2].extend(merged.pop())  # 将末尾块合并进倒数第二块。
        else:  # 末尾足够长或无法合并时停止。
            break  # 结束尾部合并循环。
    return merged  # 返回合并后的分组列表。


def _assemble_parent(  # 将一组单元组装为带准确起始页和区间页码表的父块草稿。
    units: Sequence[_Unit],  # 接收属于同一父块的单元序列。
    breadcrumb: str,  # 接收该父块所属章节路径。
    prejoined_text: str | None = None,  # 可选复用已拼接好的正文。
    prejoined_spans: list[tuple[int, int, int]] | None = None,  # 可选复用已计算的页码区间表。
) -> _ParentDraft:  # 返回封装好的父块草稿。
    if prejoined_text is not None and prejoined_spans is not None:  # 已有预拼接结果时直接复用避免重复拼接。
        text, spans = prejoined_text, prejoined_spans  # 解包传入的正文与区间表。
    else:  # 否则现场拼接单元并生成页码区间表。
        text, spans = _join_units(units)  # 生成父块正文及每个单元的字符偏移页码。
    page_start = next((unit.page for unit in units if unit.page), 0)  # 取父块内首个非零页码作为起始页。
    return _ParentDraft(text=text, breadcrumb=breadcrumb, page_start=page_start, spans=spans)  # 构造并返回父块草稿。


def _join_units(units: Sequence[_Unit]) -> tuple[str, list[tuple[int, int, int]]]:  # 拼接单元序列并记录每段正文对应的页码区间。
    parts: list[str] = []  # 收集所有正文片段及分隔符。
    spans: list[tuple[int, int, int]] = []  # 记录每个单元在结果中的字符区间和页码。
    cursor = 0  # 维护当前已拼接的字符总长度。
    for index, unit in enumerate(units):  # 顺序拼接每个单元。
        if index > 0:  # 非首个单元前插入对应分隔符。
            if unit.join_before:  # 显式指定段间空行或换行时直接使用。
                separator = unit.join_before  # 选用单元携带的结构分隔符。
            else:  # 行内衔接时根据中英文字符边界决定是否补空格。
                separator = " " if _needs_inline_space(parts[-1], unit.text) else ""  # 仅在拉丁词边界补空格，中文直接相连。
            if separator:  # 非空分隔符计入输出与偏移。
                parts.append(separator)  # 追加分隔符。
                cursor += len(separator)  # 推进字符偏移游标。
        start = cursor  # 记录当前单元正文起点。
        parts.append(unit.text)  # 追加当前单元正文。
        cursor += len(unit.text)  # 推进字符偏移游标。
        spans.append((start, cursor, unit.page))  # 登记当前单元的字符区间与来源页码。
    return "".join(parts), spans  # 返回完整拼接正文及页码区间表。


def _page_for_offset(spans: Sequence[tuple[int, int, int]], offset: int, default_page: int) -> int:  # 根据子块起始偏移在父块区间表中查找页码。
    for start, end, page in spans:  # 顺序查找覆盖该偏移的单元区间。
        if offset < end and page:  # 找到包含或紧接偏移的有效页码时立即返回。
            return page  # 返回命中的真实页码。
    return default_page  # 未命中特定有效页码时使用父块起始页。


def _needs_inline_space(left: str, right: str) -> bool:  # 判断相邻两段行内拼接时是否需要插入空格。
    if not left or not right:  # 任一侧为空时不补空格。
        return False  # 返回假。
    last = left[-1]  # 取左侧文本末尾字符。
    first = right[0]  # 取右侧文本首个字符。
    if last.isspace() or first.isspace():  # 边界已有空白时不重复加空格。
        return False  # 返回假。
    ascii_left = last.isascii() and (last.isalnum() or last in ".,!?;:)\"'")  # 判断左侧是否为拉丁词尾或英文标点。
    ascii_right = first.isascii() and (first.isalnum() or first in "([\"'")  # 判断右侧是否为拉丁词首或英文左括号引号。
    return ascii_left and ascii_right  # 仅在两侧均为拉丁文本边界时补空格。


def _join_inline(left: str, right: str) -> str:  # 按中英文自适应规则拼接两个行内文本片段。
    if _needs_inline_space(left, right):  # 拉丁文本边界补单个空格。
        return f"{left} {right}"  # 返回带空格拼接结果。
    return f"{left}{right}"  # 中文或已有空白边界直接拼接。


def _split_sentences(text: str) -> list[str]:  # 按中英文句末标点将文本拆为非空句子列表。
    return [sentence.strip() for sentence in _SENTENCE_SPLIT.split(text) if sentence and sentence.strip()]  # 清理空白并过滤空句。


def _sentence_spans(text: str) -> list[_TextSpan]:  # 将父块正文拆为保留原始字符偏移的句子范围列表。
    spans: list[_TextSpan] = []  # 初始化句子范围列表。
    cursor = 0  # 从父块开头开始扫描段落。
    for match in re.finditer(r"\n\s*\n", text):  # 按空行边界逐段切分。
        _append_paragraph_sentence_spans(text, cursor, match.start(), spans)  # 收集空行之前段落的句子偏移。
        cursor = match.end()  # 跳过空行分隔符继续扫描。
    _append_paragraph_sentence_spans(text, cursor, len(text), spans)  # 收集最后一段的句子偏移。
    return spans  # 返回有序句子范围列表。


def _append_paragraph_sentence_spans(  # 提取单个段落区间内各句在原文中的精确起止下标。
    text: str, para_start: int, para_end: int, out: list[_TextSpan]  # 接收原文、段落起止下标与输出列表。
) -> None:  # 原地向输出列表追加句子范围。
    segment = text[para_start:para_end]  # 截取当前段落原文。
    if not segment.strip():  # 忽略全空白段落。
        return  # 直接结束。
    if _is_protected_block(segment.strip()):  # 围栏代码或管道表格按行生成范围，避免从句号劈开。
        offset = para_start  # 记录当前行在原文中的起始偏移。
        for line in segment.splitlines(keepends=True):  # 逐行保留原始换行长度以便精确定位。
            trimmed = line.strip()  # 检查当前行是否有可见字符。
            if trimmed:  # 非空行登记为一个片段范围。
                lead = len(line) - len(line.lstrip())  # 计算行首前导空白长度。
                trail = len(line) - len(line.rstrip())  # 计算行尾空白与换行长度。
                out.append(_TextSpan(start=offset + lead, end=offset + len(line) - trail))  # 登记该行的精确字符范围。
            offset += len(line)  # 推进到下一行起点。
        return  # 受保护块处理完毕。

    local_start = 0  # 记录当前句在段落切片内的起点。
    for match in _SENTENCE_SPLIT.finditer(segment):  # 查找段内所有句末切点。
        piece = segment[local_start : match.start()]  # 取出当前句切片。
        if piece.strip():  # 非空句换算为原文绝对偏移并登记。
            lead = len(piece) - len(piece.lstrip())  # 计算句首前导空白长度。
            trail = len(piece) - len(piece.rstrip())  # 计算句尾空白长度。
            out.append(_TextSpan(start=para_start + local_start + lead, end=para_start + match.start() - trail))  # 登记该句精确范围。
        local_start = match.end()  # 将下一句起点移过切点空白。

    tail = segment[local_start:]  # 处理段尾最后一句。
    if tail.strip():  # 非空尾句换算为原文绝对偏移并登记。
        lead = len(tail) - len(tail.lstrip())  # 计算尾句前导空白长度。
        trail = len(tail) - len(tail.rstrip())  # 计算尾句末尾空白长度。
        out.append(_TextSpan(start=para_start + local_start + lead, end=para_end - trail))  # 登记尾句精确范围。


def _split_long_span(  # 对超过子块目标长度的单句或长串按自然边界滑动切分并保留偏移。
    text: str, span_start: int, span_end: int, *, target: int, overlap: int  # 接收原文、单句起止范围与子块参数。
) -> list[tuple[str, int]]:  # 返回切分出的子块正文及其在原文中的起始偏移。
    pieces: list[tuple[str, int]] = []  # 初始化结果列表。
    start = span_start  # 从该长句起点开始切分。
    while start < span_end:  # 循环切分直到覆盖整个长句范围。
        end = min(start + target, span_end)  # 计算本块理想结束下标。
        if end < span_end:  # 尚未到达末尾时向前寻找自然断点。
            boundary = _find_boundary(text, start, end, target)  # 在后半窗口寻找标点、换行或空格。
            if boundary is not None:  # 找到合适断点时收敛结束位置。
                end = boundary  # 采用自然断点作为结束下标。
        raw = text[start:end]  # 取出当前切分片段。
        stripped = raw.strip()  # 清理两端空白。
        if stripped:  # 非空片段加入结果列表。
            lead = len(raw) - len(raw.lstrip())  # 计算前导空白以还原真实起点偏移。
            pieces.append((stripped, start + lead))  # 保存正文与绝对起始偏移。
        if end >= span_end:  # 已覆盖到范围末尾时退出。
            break  # 结束循环。
        start = max(end - overlap, start + 1)  # 按重叠量回退并确保起点严格前进。
    return pieces  # 返回该长句切出的全部子块。


def _hard_split(text: str, max_chars: int) -> list[str]:  # 无句界长串超限时按字符数切分，优先从空白处断开。
    """无句界长串超限时按字符数切分，优先从空白处断开。"""
    pieces: list[str] = []  # 初始化片段列表为空列表。
    start = 0  # 将起点设为零。
    length = len(text)  # 读取文本总长度。
    while start < length:  # 在起点小于总长期间重复切分。
        end = min(start + max_chars, length)  # 计算本段最大结束位置。
        if end < length:  # 尚未到达末尾时在后半段查找空格。
            window = text.rfind(" ", start + max_chars // 2, end)  # 在允许长度的后半段反向寻找空格，尽量避免切断单词。
            if window > start:  # 找到有效空格时在该空格处断开。
                end = window  # 将终点设为找到的空格下标。
        piece = text[start:end].strip()  # 截取并清理首尾空白。
        if piece:  # 跳过纯空白切片。
            pieces.append(piece)  # 将片段加入片段列表。
        start = end  # 推进下一段起点。
    return pieces  # 返回片段列表。


def _find_boundary(text: str, start: int, end: int, target: int) -> int | None:  # 从目标末尾向前查找句子、换行或空格边界。
    """从目标末尾向前查找句子、换行或空格边界。"""
    lower_bound = max(start + target // 2, start)  # 限定回溯下界，避免为找边界产生过短子块。
    for pattern in ("\n\n", "。", "！", "？", "；", ". ", "! ", "? ", "; ", "\n", " "):  # 依次寻找段末、句末标点、换行与空格。
        position = text.rfind(pattern, lower_bound, end)  # 查找区间内分隔符最后出现的位置。
        if position != -1:  # 找到匹配分隔符时包含它作为当前块结尾。
            return position + len(pattern)  # 返回包含分隔符在内的结束位置。
    return None  # 区间内未找到自然边界时返回空值。


def _cosine(left: list[float], right: list[float]) -> float:  # 定义计算余弦相似度的处理逻辑。
    dot = sum(a * b for a, b in zip(left, right, strict=True))  # 逐维相乘求和，得到两个向量的点积。
    left_norm = sum(a * a for a in left) ** 0.5  # 对左向量各维平方求和再开方，得到向量模长。
    right_norm = sum(b * b for b in right) ** 0.5  # 用相同方法求右向量的模长。
    if left_norm == 0 or right_norm == 0:  # 存在零向量时单独处理，避免除零。
        return 0.0  # 返回零相似度。
    return dot / (left_norm * right_norm)  # 以点积除以两向量模长之积得到余弦相似度。


def _percentile(values: list[float], percentile: int) -> float:  # 定义计算百分位数的处理逻辑。
    if not values:  # 空列表时返回零阈值。
        return 0.0  # 返回零值。
    ordered = sorted(values)  # 将样本按升序排列。
    clamped = min(max(percentile, 0), 100)  # 将请求百分位约束在零到一百之间。
    index = int(round((clamped / 100) * (len(ordered) - 1)))  # 将百分位换算为有序样本上的最近下标。
    return ordered[index]  # 返回对应百分位处的观测值。


def parent_breadcrumb(parent_text: str) -> str:  # 没有标题路径时，用父块首行生成简短的位置提示。
    """没有标题路径时，用父块首行生成简短的位置提示。"""
    first_line = parent_text.strip().split("\n", 1)[0]  # 取父块首行作为位置提示的标识来源。
    digest = hashlib.sha256(first_line.encode("utf-8")).hexdigest()[:8]  # 截取首行摘要的前八个十六进制字符。
    return f"segment-{digest}"  # 为没有标题路径的片段生成简短的位置标识。
