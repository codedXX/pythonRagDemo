"""验证父子两级切块的大小、重叠范围和切分边界。"""

from __future__ import annotations  # 延后解析类型注解，允许引用尚未定义的类型。

import pytest  # 引入测试框架。

from rag_demo.chunking.chunker import Chunker, _cosine, _percentile  # 从 rag_demo.chunking.chunker 引入本模块使用的类型和工具。
from rag_demo.config import ChunkingSettings  # 从 rag_demo.config 导入切块配置。
from rag_demo.parsers.base import ParsedDocument, SegmentKind, StructuralSegment  # 从 rag_demo.parsers.base 引入本模块使用的类型和工具。


def _segment(  # 定义结构片段的处理逻辑。
    text: str,  # 接收文本参数。
    kind: SegmentKind = SegmentKind.PARAGRAPH,  # 接收类别参数。
    page: int = 1,  # 接收页码参数。
    path: tuple[str, ...] = (),  # 接收路径参数。
    depth: int = 0,  # 接收标题层级参数。
) -> StructuralSegment:  # 结束参数声明，进入函数或语句主体。
    return StructuralSegment(  # 返回结构片段的结果。
        text=text, kind=kind, page=page, heading_path=path, depth=depth  # 传入标题层级参数。
    )  # 结束当前多行表达式。


def _document(*segments: StructuralSegment, name: str = "doc.md") -> ParsedDocument:  # 定义文档的处理逻辑。
    return ParsedDocument(  # 返回解析文档的结果。
        name=name,  # 传入名称参数。
        segments=list(segments),  # 传入结构片段列表参数。
        page_count=1,  # 传入总页数参数。
        char_count=sum(len(s.text) for s in segments),  # 传入字符数参数。
    )  # 结束当前多行表达式。


def _chunker(**overrides) -> Chunker:  # 定义测试分块器的处理逻辑。
    base = dict(  # 将基础值设为按字段构造的字典。
        parent_target_chars=400,  # 传入父块目标字符数参数。
        parent_max_chars=600,  # 传入父块字符上限参数。
        child_target_chars=150,  # 传入子块目标字符数参数。
        child_overlap_chars=30,  # 传入相邻子块重叠字符数参数。
        semantic_enabled=False,  # 传入语义切分开关参数。
    )  # 结束当前多行表达式。
    base.update(overrides)  # 用覆盖项更新基础值。
    return Chunker(ChunkingSettings(**base))  # 返回分块器的结果。


class TestParentChildStructure:  # 定义 TestParentChildStructure 类型。
    def test_every_child_has_a_resolvable_parent(self):  # 验证各子块引用的父块均存在。
        document = _document(_segment("word " * 200))  # 将文档设为文档的结果。

        result = _chunker().chunk(document, "doc1")  # 将结果设为片段的结果。

        parent_ids = {p.parent_id for p in result.parents}  # 将parent_ids设为从父块列表中提取的各项。
        assert result.children  # 确认子块列表有效。
        assert all(child.parent_id in parent_ids for child in result.children)  # 确认每一项均满足“parent_ids包含子块的所属父块标识”。

    def test_every_parent_has_at_least_one_child(self):  # 验证每个父块至少有一个子块。
        document = _document(_segment("a short paragraph"))  # 将文档设为文档的结果。

        result = _chunker().chunk(document, "doc1")  # 将结果设为片段的结果。

        with_children = {child.parent_id for child in result.children}  # 将with_children设为从子块列表中提取的各项。
        assert {p.parent_id for p in result.parents} == with_children  # 确认从父块列表中提取的各项等于with_children。

    def test_parents_respect_the_maximum(self):  # 验证父块长度符合配置上限。
        document = _document(_segment("sentence. " * 300))  # 将文档设为文档的结果。

        result = _chunker().chunk(document, "doc1")  # 将结果设为片段的结果。

        assert result.parents  # 确认父块列表有效。
        assert all(len(p.text) <= 600 for p in result.parents)  # 确认每一项均满足“片段的文本的数量不超过600”。

    def test_children_respect_the_target_plus_overlap(self):  # 验证子块长度不超过目标长度与重叠余量之和。
        document = _document(_segment("word " * 200))  # 将文档设为文档的结果。

        result = _chunker().chunk(document, "doc1")  # 将结果设为片段的结果。

        # 子块超出目标长度的部分应落在重叠余量内。
        assert all(len(c.text) <= 150 + 30 for c in result.children)  # 确认每一项均满足“候选项的文本的数量不超过150加上30”。

    def test_parent_ids_are_unique(self):  # 验证各父块标识唯一。
        document = _document(*[_segment("paragraph number " * 20) for _ in range(6)])  # 将文档设为文档的结果。

        result = _chunker().chunk(document, "doc1")  # 将结果设为片段的结果。

        ids = [p.parent_id for p in result.parents]  # 将标识列表设为从父块列表中提取的各项。
        assert len(ids) == len(set(ids))  # 确认标识列表的数量等于去重集合的数量。

    def test_child_ids_are_unique(self):  # 验证各子块标识唯一。
        document = _document(_segment("word " * 400))  # 将文档设为文档的结果。

        result = _chunker().chunk(document, "doc1")  # 将结果设为片段的结果。

        ids = [c.id for c in result.children]  # 将标识列表设为从子块列表中提取的各项。
        assert len(ids) == len(set(ids))  # 确认标识列表的数量等于去重集合的数量。


class TestStructuralPreference:  # 定义 TestStructuralPreference 类型。
    def test_headings_become_breadcrumbs(self):  # 验证文档标题成为位置路径。
        document = _document(  # 将文档设为文档的结果。
            _segment("# Chapter One", SegmentKind.HEADING, depth=1, path=("Chapter One",)),  # 为结构片段提供输入。
            _segment("Body text under chapter one.", path=("Chapter One",)),  # 为结构片段提供输入。
        )  # 结束当前多行表达式。

        result = _chunker().chunk(document, "doc1")  # 将结果设为片段的结果。

        assert result.parents[0].breadcrumb == "Chapter One"  # 确认标题路径等于“Chapter One”。

    def test_nested_headings_form_a_path(self):  # 验证嵌套标题构成层级路径且不产出纯标题孤立块。
        document = _document(  # 将文档设为文档的结果。
            _segment("# Top", SegmentKind.HEADING, depth=1, path=("Top",)),  # 为结构片段提供输入。
            _segment("## Sub", SegmentKind.HEADING, depth=2, path=("Top", "Sub")),  # 为结构片段提供输入。
            _segment("Detail text.", path=("Top", "Sub")),  # 为结构片段提供输入。
        )  # 结束当前多行表达式。

        result = _chunker().chunk(document, "doc1")  # 将结果设为片段的结果。

        assert len(result.parents) == 1  # 外层纯标题组被过滤，仅保留含正文的父块。
        assert result.parents[0].breadcrumb == "Top > Sub"  # 确认正文父块继承完整嵌套标题路径。
        assert all(p.text.strip() != "# Top" for p in result.parents)  # 确认没有仅含外层标题的父块。
        assert all(c.text.strip() != "# Top" for c in result.children)  # 确认没有仅含外层标题的子块。

    def test_children_inherit_the_breadcrumb(self):  # 确认子块携带重排所需的标题路径。
        """确认子块携带重排所需的标题路径。"""
        document = _document(  # 将文档设为文档的结果。
            _segment("# Guide", SegmentKind.HEADING, depth=1, path=("Guide",)),  # 为结构片段提供输入。
            _segment("word " * 200, path=("Guide",)),  # 为结构片段提供输入。
        )  # 结束当前多行表达式。

        result = _chunker().chunk(document, "doc1")  # 将结果设为片段的结果。

        assert result.children  # 确认子块列表有效。
        assert all(c.breadcrumb == "Guide" for c in result.children)  # 确认每一项均满足“候选项的标题路径等于“Guide””。

    def test_small_segments_are_merged_into_one_parent(self):  # 验证较短的片段可以合并成一个父块。
        document = _document(  # 将文档设为文档的结果。
            _segment("First short paragraph."),  # 为结构片段提供输入。
            _segment("Second short paragraph."),  # 为结构片段提供输入。
        )  # 结束当前多行表达式。

        result = _chunker().chunk(document, "doc1")  # 将结果设为片段的结果。

        assert len(result.parents) == 1  # 确认结果的父块列表的数量等于1。
        assert "First short paragraph" in result.parents[0].text  # 确认文本包含“First short paragraph”。
        assert "Second short paragraph" in result.parents[0].text  # 确认文本包含“Second short paragraph”。


class TestOversizedHandling:  # 定义 TestOversizedHandling 类型。
    def test_oversized_segment_is_split(self):  # 验证过长的片段会继续切分。
        document = _document(_segment("A sentence of reasonable length. " * 100))  # 将文档设为文档的结果。

        result = _chunker(parent_max_chars=300).chunk(document, "doc1")  # 将结果设为片段的结果。

        assert len(result.parents) > 1  # 确认结果的父块列表的数量大于1。
        assert all(len(p.text) <= 300 for p in result.parents)  # 确认每一项均满足“片段的文本的数量不超过300”。

    def test_splitting_prefers_sentence_boundaries(self):  # 验证优先在句子边界切分。
        text = ". ".join(f"Sentence number {i}" for i in range(80)) + "."  # 将文本设为拼接后的从指定的下标范围中提取的各项加上“.”。
        document = _document(_segment(text))  # 将文档设为文档的结果。

        result = _chunker(parent_max_chars=300).chunk(document, "doc1")  # 将结果设为片段的结果。

        # 检查片段在句末结束，避免截断单词。
        for parent in result.parents[:-1]:  # 遍历父块列表的指定区间，逐项取得父块。
            assert parent.text.rstrip()[-1] in ".!?。！？"  # 确认“.!?。！？”包含rstrip的结果中对应的项。

    def test_no_text_is_lost_when_splitting(self):  # 验证切分前后的正文完整。
        words = [f"w{i}" for i in range(500)]  # 将words设为从指定的下标范围中提取的各项。
        document = _document(_segment(" ".join(words)))  # 将文档设为文档的结果。

        result = _chunker(parent_max_chars=300).chunk(document, "doc1")  # 将结果设为片段的结果。

        combined = " ".join(p.text for p in result.parents)  # 将combined设为拼接后的从父块列表中提取的各项。
        for word in words:  # 遍历words，逐项取得词条。
            assert word in combined  # 确认词条包含在combined。

    def test_without_screen_text_is_hard_split(self):  # 验证缺少自然分隔符时按长度切分。
        document = _document(_segment("x" * 5000))  # 将文档设为文档的结果。

        result = _chunker(parent_max_chars=300).chunk(document, "doc1")  # 将结果设为片段的结果。

        assert all(len(p.text) <= 300 for p in result.parents)  # 确认每一项均满足“片段的文本的数量不超过300”。


class TestSemanticFallback:  # 定义 TestSemanticFallback 类型。
    def test_semantic_detection_not_used_when_structure_suffices(self):  # 普通文档无需进入成本较高的语义切分流程。
        """普通文档无需进入成本较高的语义切分流程。"""

        class Forbidden:  # 定义 Forbidden 类型。
            def embed_texts(self, texts):  # 定义批量生成文本向量的处理逻辑。
                raise AssertionError("semantic splitting should not have been used")  # 向上抛出断言异常。

        chunker = Chunker(  # 将分块器设为分块器的结果。
            ChunkingSettings(  # 为切块配置提供输入。
                parent_target_chars=400,  # 传入父块目标字符数参数。
                parent_max_chars=600,  # 传入父块字符上限参数。
                child_target_chars=150,  # 传入子块目标字符数参数。
                child_overlap_chars=30,  # 传入相邻子块重叠字符数参数。
                semantic_enabled=True,  # 传入语义切分开关参数。
            ),  # 结束当前多行表达式。
            embedder=Forbidden(),  # 传入向量服务参数。
        )  # 结束当前多行表达式。
        document = _document(_segment("short text"))  # 将文档设为文档的结果。

        chunker.chunk(document, "doc1")  # 此调用应正常完成。

    def test_semantic_detection_splits_oversized_text(self):  # 验证过长文本真正调用向量服务并按话题边界拆分。
        class FakeEmbedder:  # 构造两个差异明显的话题并统计调用次数。
            """构造两个差异明显的话题，验证能找出切分边界。"""

            def __init__(self) -> None:  # 初始化调用计数与输入记录。
                self.calls = 0  # 记录向量接口被调用的次数。
                self.last_batch_size = 0  # 记录最近一次提交的窗口数量。

            def embed_texts(self, texts):  # 定义批量生成文本向量的处理逻辑。
                self.calls += 1  # 累计向量接口调用次数。
                self.last_batch_size = len(texts)  # 记录本批次编码的单元数。
                vectors = []  # 初始化向量列表为空列表。
                for text in texts:  # 遍历待编码文本，逐项取得文本。
                    if "cats" in text or "feline" in text:  # 属于猫科话题的文本映射到第一维。
                        vectors.append([1.0, 0.0, 0.0])  # 将猫科话题向量加入列表。
                    else:  # 其余话题映射到第二维。
                        vectors.append([0.0, 1.0, 0.0])  # 将汽车话题向量加入列表。
                return vectors  # 返回向量列表。

        embedder = FakeEmbedder()  # 创建带统计功能的模拟向量服务。
        chunker = Chunker(  # 构造开启语义切分的分块器。
            ChunkingSettings(  # 传入超限切块测试参数。
                parent_target_chars=200,  # 传入父块目标字符数参数。
                parent_max_chars=200,  # 传入父块字符上限参数。
                child_target_chars=80,  # 传入子块目标字符数参数。
                child_overlap_chars=10,  # 传入相邻子块重叠字符数参数。
                semantic_enabled=True,  # 开启语义切分开关。
                semantic_break_percentile=50,  # 传入语义距离切分百分位参数。
            ),  # 结束配置构造。
            embedder=embedder,  # 注入模拟向量服务。
        )  # 结束分块器构造。
        text = " ".join(["cats are feline animals."] * 6 + ["cars burn petrol."] * 6)  # 构造跨两类话题的超长单段文本。
        document = _document(_segment(text))  # 组装单段测试文档。

        result = chunker.chunk(document, "doc1")  # 执行文档切分。

        assert embedder.calls == 1  # 确认向量服务确实被一次性批量调用。
        assert embedder.last_batch_size < 12  # 确认窗口聚合减少了待编码单元数量。
        assert len(result.parents) == 2  # 确认恰好在话题边界处切为两个父块。
        assert "cats" in result.parents[0].text and "cars" not in result.parents[0].text  # 确认第一父块只含猫科话题。
        assert "cars" in result.parents[1].text and "cats" not in result.parents[1].text  # 确认第二父块只含汽车话题。

    def test_failing_embedder_falls_back_to_structure(self):  # 验证向量服务失败后退回结构切分。
        class Broken:  # 模拟抛出异常的向量服务并记录调用次数。
            def __init__(self) -> None:  # 初始化调用计数器。
                self.calls = 0  # 记录触发向量调用的次数。

            def embed_texts(self, texts):  # 定义批量生成文本向量的处理逻辑。
                self.calls += 1  # 累计调用次数以确认确实尝试过语义切分。
                raise RuntimeError("provider down")  # 向上抛出运行时错误。

        broken = Broken()  # 创建故障向量服务实例。
        chunker = Chunker(  # 构造开启语义切分的分块器。
            ChunkingSettings(  # 传入测试配置。
                parent_target_chars=200,  # 传入父块目标字符数参数。
                parent_max_chars=200,  # 传入父块字符上限参数。
                child_target_chars=80,  # 传入子块目标字符数参数。
                child_overlap_chars=10,  # 传入相邻子块重叠字符数参数。
                semantic_enabled=True,  # 开启语义切分开关。
            ),  # 结束配置构造。
            embedder=broken,  # 注入故障向量服务。
        )  # 结束分块器构造。
        document = _document(_segment("Sentence about something. " * 40))  # 构造超限测试文档。

        result = chunker.chunk(document, "doc1")  # 执行文档切分。

        assert broken.calls == 1  # 确认确实进入语义路径并捕获了向量异常。
        assert result.parents  # 确认回退结构切分后仍产出有效父块。
        assert all(len(p.text) <= 200 for p in result.parents)  # 确认回退后的所有父块均不超上限。

    def test_headingless_multi_paragraph_group_splits_at_topic_boundary(self):  # 验证无标题多段文档（如 PDF）在话题转换处切分父块。
        class TopicEmbedder:  # 为检索和数据库两类中文话题返回正交向量。
            def __init__(self) -> None:  # 初始化调用计数。
                self.calls = 0  # 记录调用次数。

            def embed_texts(self, texts):  # 按关键词返回正交话题向量。
                self.calls += 1  # 累计调用次数。
                return [[1.0, 0.0] if "猫咪" in t else [0.0, 1.0] for t in texts]  # 区分两个独立话题。

        embedder = TopicEmbedder()  # 创建话题模拟向量服务。
        chunker = Chunker(  # 构造模拟 PDF 参数的分块器。
            ChunkingSettings(  # 设置父块上限大于单段但小于整组总长。
                parent_target_chars=400,  # 设置目标长度。
                parent_max_chars=500,  # 设置硬上限为五百字符。
                child_target_chars=150,  # 设置子块目标长度。
                child_overlap_chars=30,  # 设置子块重叠长度。
                semantic_enabled=True,  # 开启语义切分。
                semantic_break_percentile=80,  # 设置高分位切分阈值。
                semantic_window_chars=120,  # 设置语义窗口长度。
            ),  # 结束配置构造。
            embedder=embedder,  # 注入模拟向量服务。
        )  # 结束分块器构造。
        p1 = "猫咪喜欢在窗台晒太阳。猫咪每天都会仔细舔毛清洁自己。猫咪在夜晚的视力非常敏锐。" * 3  # 构造第一页约百余字猫科段落。
        p2 = "猫咪对移动的小物体格外好奇。猫咪开心时会发出轻柔的呼噜声。猫咪擅长轻巧地跳跃。" * 3  # 构造第二页约百余字猫科段落。
        p3 = "汽车发动机通过燃烧燃料输出动力。汽车底盘决定了高速行驶时的稳定性。汽车制动系统保障行车安全。" * 3  # 构造第三页汽车段落。
        p4 = "汽车轮胎需要定期检查胎压与磨损。汽车变速箱协调转速与扭矩输出。汽车保养能显著延长使用寿命。" * 3  # 构造第四页汽车段落。
        document = _document(  # 构造无标题的多页段落文档。
            _segment(p1, page=1),  # 放入第 1 页猫科段。
            _segment(p2, page=2),  # 放入第 2 页猫科段。
            _segment(p3, page=3),  # 放入第 3 页汽车段。
            _segment(p4, page=4),  # 放入第 4 页汽车段。
            name="guide.pdf",  # 模拟 PDF 文件名。
        )  # 结束文档构造。

        result = chunker.chunk(document, "pdf1")  # 执行分块。

        assert embedder.calls == 1  # 整组只做一次批量向量化。
        assert len(result.parents) == 2  # 在猫科与汽车交界处切成两个父块。
        assert "猫咪" in result.parents[0].text and "汽车" not in result.parents[0].text  # 首父块完全属于猫科话题。
        assert "汽车" in result.parents[1].text and "猫咪" not in result.parents[1].text  # 次父块完全属于汽车话题。
        assert "。 " not in result.parents[0].text  # 中文句号后不插入多余空格。
        assert result.parents[0].page_start == 1  # 首父块记录第 1 页。
        assert result.parents[1].page_start == 3  # 次父块准确记录第 3 页而非首页。

    def test_single_oversized_chinese_segment_splits_semantically_without_hard_cut(self):  # 验证超长中文单段真正走语义切分且无中文硬截断。
        class ChineseTopicEmbedder:  # 区分天气与美食两类中文话题。
            def __init__(self) -> None:  # 初始化调用次数。
                self.calls = 0  # 记录调用次数。

            def embed_texts(self, texts):  # 按主题生成正交向量。
                self.calls += 1  # 累计调用次数。
                return [[1.0, 0.0] if "天气" in t else [0.0, 1.0] for t in texts]  # 返回两类正交向量。

        embedder = ChineseTopicEmbedder()  # 创建中文话题向量服务。
        chunker = Chunker(  # 构造开启语义切分的分块器。
            ChunkingSettings(  # 传入较小上限以触发单段语义拆分。
                parent_target_chars=240,  # 设置目标长度。
                parent_max_chars=260,  # 设置上限为二百六十字符。
                child_target_chars=100,  # 设置子块目标长度。
                child_overlap_chars=20,  # 设置子块重叠长度。
                semantic_enabled=True,  # 开启语义切分。
                semantic_break_percentile=80,  # 设置距离分位。
                semantic_window_chars=60,  # 设置句窗口长度。
            ),  # 结束配置构造。
            embedder=embedder,  # 注入模拟向量服务。
        )  # 结束分块器构造。
        text = "今天北京天气晴朗微风和煦适合出门散步。" * 10 + "川菜讲究麻辣鲜香其中麻婆豆腐非常经典。" * 10  # 构造含两类话题的单段长中文。
        document = _document(_segment(text))  # 构造单段文档。

        result = chunker.chunk(document, "zh1")  # 执行文档切分。

        assert embedder.calls == 1  # 确认超长中文单段没有被句切分短路。
        assert len(result.parents) == 2  # 按两类话题拆为两个父块。
        assert all(len(p.text) <= 260 for p in result.parents)  # 确认每个父块不超过上限。
        assert all(p.text.endswith("。") for p in result.parents)  # 确认均在完整中文句末结束而非硬截断。
        assert all("。 " not in p.text for p in result.parents)  # 确认中文句间未插入空格。

    def test_uniform_distances_and_oversized_single_topic_split_recursively(self):  # 验证全等距离不逐句切碎，且超限话题按最大距离递归二分。
        class UniformEmbedder:  # 为所有单元返回完全相同的向量。
            def __init__(self) -> None:  # 初始化调用次数。
                self.calls = 0  # 记录调用次数。

            def embed_texts(self, texts):  # 返回全一向量使所有相邻距离为零。
                self.calls += 1  # 累计调用次数。
                return [[1.0, 0.0] for _ in texts]  # 每个单元返回相同向量。

        embedder = UniformEmbedder()  # 创建全等向量服务。
        chunker = Chunker(  # 构造开启语义切分的分块器。
            ChunkingSettings(  # 设置测试参数。
                parent_target_chars=200,  # 设置目标长度。
                parent_max_chars=240,  # 设置上限。
                child_target_chars=80,  # 设置子块长度。
                child_overlap_chars=15,  # 设置子块重叠。
                semantic_enabled=True,  # 开启语义切分。
                semantic_break_percentile=88,  # 设置分位阈值。
                semantic_window_chars=60,  # 设置窗口大小。
            ),  # 结束配置构造。
            embedder=embedder,  # 注入全等向量服务。
        )  # 结束分块器构造。
        text = "这是一个持续讨论相同主题的完整句子。" * 25  # 构造超过上限的单一主题长文本。
        document = _document(_segment(text))  # 组装文档。

        result = chunker.chunk(document, "u1")  # 执行分块。

        assert embedder.calls == 1  # 确认只调用一次向量服务。
        assert 2 <= len(result.parents) <= 4  # 确认通过均衡二分得到合理父块数而非逐句切碎。
        assert all(len(p.text) <= 240 for p in result.parents)  # 确认全部父块合规。
        assert all(p.text.endswith("。") for p in result.parents)  # 确认无中文硬截断。

    def test_fenced_code_and_pipe_table_are_protected_in_semantic_splitting(self):  # 验证围栏代码和管道表格在语义切分中保持完整。
        class SpyEmbedder:  # 记录参与语义编码的单元文本并返回区分向量。
            def __init__(self) -> None:  # 初始化记录字段。
                self.seen_units: list[str] = []  # 保存提交向量化的单元正文。

            def embed_texts(self, texts):  # 记录单元并返回向量。
                self.seen_units = list(texts)  # 留存本次编码的所有单元。
                return [[1.0, 0.0] if "配置" in t else [0.0, 1.0] for t in texts]  # 按关键词生成向量。

        code_block = "```python\ndef check():\n    a = 'one. two; three!'\n    return a\n```"  # 构造内含句末标点的围栏代码块。
        table_block = "| 参数 | 默认值 |\n| --- | --- |\n| timeout | 30s. 必填。 |\n| retry | 3次。 |"  # 构造内含句号的管道表格。
        prose_a = "这是配置说明正文。它详细解释了初始化步骤。请务必按顺序核对每一项配置参数。" * 4  # 构造前段说明正文。
        prose_b = "这是运维监控说明。系统会定期上报运行指标。出现告警时需要立即排查服务日志。" * 4  # 构造后段监控正文。
        embedder = SpyEmbedder()  # 创建带记录的向量服务。
        chunker = Chunker(  # 构造开启语义切分的分块器。
            ChunkingSettings(  # 传入适中上限以触发组级语义切分。
                parent_target_chars=300,  # 设置目标长度。
                parent_max_chars=360,  # 设置硬上限。
                child_target_chars=120,  # 设置子块长度。
                child_overlap_chars=20,  # 设置重叠长度。
                semantic_enabled=True,  # 开启语义切分。
                semantic_break_percentile=80,  # 设置分位阈值。
                semantic_window_chars=90,  # 设置语义窗口大小。
            ),  # 结束配置构造。
            embedder=embedder,  # 注入记录型向量服务。
        )  # 结束分块器构造。
        document = _document(  # 构造混排正文、代码块与表格的章节文档。
            _segment("# 指南", SegmentKind.HEADING, depth=1, path=("指南",)),  # 章节标题。
            _segment(prose_a, path=("指南",)),  # 前段正文。
            _segment(code_block, path=("指南",)),  # 完整代码块片段。
            _segment(table_block, path=("指南",)),  # 完整表格片段。
            _segment(prose_b, path=("指南",)),  # 后段正文。
        )  # 结束文档构造。

        result = chunker.chunk(document, "md1")  # 执行文档切分。

        assert code_block in embedder.seen_units  # 确认代码块作为单个整体单元未被按句号切开。
        assert table_block in embedder.seen_units  # 确认管道表格作为单个整体单元未被按句号切开。
        assert any(code_block in p.text for p in result.parents)  # 确认最终父块中完整保留围栏代码块。
        assert any(table_block in p.text for p in result.parents)  # 确认最终父块中完整保留管道表格。
        assert all(len(p.text) <= 360 for p in result.parents)  # 确认所有父块满足上限。

    def test_short_tail_merge_respects_exact_joined_length(self):  # 验证短块合并计入分隔符长度，不会越界导致结果被丢弃。
        class BoundaryEmbedder:  # 在三个区域间制造高语义距离以触发合并逻辑。
            def __init__(self) -> None:  # 初始化调用计数。
                self.calls = 0  # 记录调用次数。

            def embed_texts(self, texts):  # 为每段生成不同方向向量。
                self.calls += 1  # 累计调用次数。
                return [[1.0, 0.0] if "甲" in t else ([0.0, 1.0] if "乙" in t else [0.5, 0.5]) for t in texts]  # 区分三个片段。

        embedder = BoundaryEmbedder()  # 创建模拟向量服务。
        chunker = Chunker(  # 构造精确测试边界的分块器。
            ChunkingSettings(  # 设置较小上限测试合并边界。
                parent_target_chars=180,  # 设置目标长度。
                parent_max_chars=200,  # 设置硬上限为二百字符。
                child_target_chars=80,  # 设置子块长度。
                child_overlap_chars=10,  # 设置重叠长度。
                semantic_enabled=True,  # 开启语义切分。
                semantic_break_percentile=50,  # 设置分位阈值。
                semantic_window_chars=50,  # 设置窗口大小。
            ),  # 结束配置构造。
            embedder=embedder,  # 注入向量服务。
        )  # 结束分块器构造。
        document = _document(  # 构造含极短尾部段落的文档。
            _segment("甲主题详细说明内容。" * 14, page=1),  # 约 140 字符首段。
            _segment("乙主题补充说明内容。" * 10, page=2),  # 约 100 字符中段。
            _segment("丙短尾结论。", page=3),  # 极短尾部碎片。
        )  # 结束文档构造。

        result = chunker.chunk(document, "m1")  # 执行分块。

        assert embedder.calls == 1  # 确认使用了语义切分。
        assert all(len(p.text) <= 200 for p in result.parents)  # 确认合并后严格不超过上限。
        assert result.parents[-1].text.endswith("丙短尾结论。")  # 确认极短尾段已向前并入末父块而非孤立。
        assert len(result.parents[-1].text) > len("丙短尾结论。")  # 确认末尾父块包含前文与尾段。


class TestChildSplitting:  # 定义 TestChildSplitting 类型。
    def test_overlap_makes_boundary_sentences_whole(self):  # 验证边界附近的句子可由重叠区域保全。
        text = "".join(f"S{i:03d}." for i in range(60))  # 将文本设为拼接后的从指定的下标范围中提取的各项。
        document = _document(_segment(text))  # 将文档设为文档的结果。

        result = _chunker().chunk(document, "doc1")  # 将结果设为片段的结果。

        joined = [c.text for c in result.children]  # 将拼接结果设为从子块列表中提取的各项。
        assert len(joined) > 1  # 确认拼接结果的数量大于1。
        # 相邻子块重叠，前一块的尾部应出现在下一块内。
        assert joined[0][-10:] in joined[1]  # 确认拼接结果的第二项包含拼接结果中对应的项的指定区间。

    def test_short_parent_yields_one_child(self):  # 验证短父块只生成一个子块。
        document = _document(_segment("tiny"))  # 将文档设为文档的结果。

        result = _chunker().chunk(document, "doc1")  # 将结果设为片段的结果。

        assert len(result.children) == 1  # 确认结果的子块列表的数量等于1。
        assert result.children[0].text == "tiny"  # 确认文本等于“tiny”。

    def test_child_overlap_aligns_to_complete_sentences(self):  # 验证多句父块切子块时重叠起点落在完整句子开头。
        sentences = [f"第{i}句说明系统运行的核心规则与边界条件。" for i in range(1, 16)]  # 构造十五句完整中文句子。
        document = _document(_segment("".join(sentences)))  # 构造中文测试文档。

        result = _chunker(child_target_chars=90, child_overlap_chars=30).chunk(document, "doc1")  # 按目标与重叠参数切分。

        assert len(result.children) >= 3  # 确认切出多个子块。
        for child in result.children:  # 逐一检查每个子块的起止完整性。
            assert child.text.startswith("第")  # 确认每个子块都从完整句子开头起步。
            assert child.text.endswith("。")  # 确认每个子块都在完整句末结束。
            assert len(child.text) <= 90  # 确认子块长度不超过目标上限。
        for prev, curr in zip(result.children, result.children[1:], strict=False):  # 检查相邻子块之间存在整句重叠。
            last_sentence = "第" + prev.text.rsplit("第", 1)[1]  # 提取前一块最后一句完整内容。
            assert curr.text.startswith(last_sentence) or last_sentence in curr.text  # 确认后一块包含前一块的末尾完整句。

    def test_multipage_pdf_preserves_accurate_parent_and_child_pages(self):  # 验证无标题多页 PDF 保留父块与子块的真实页码。
        segments = [  # 构造跨越五页的无标题 PDF 段落。
            _segment(f"第{page}页的正文记录了本页独有的实验参数与观测结果。" * 8, page=page)  # 每页约两百字。
            for page in range(1, 6)  # 覆盖第 1 到第 5 页。
        ]  # 完成多页片段列表。
        document = _document(*segments, name="report.pdf")  # 组装多页 PDF 文档。

        result = _chunker(parent_target_chars=350, parent_max_chars=500, child_target_chars=120, child_overlap_chars=25).chunk(  # 按跨页配置切分。
            document, "pdf_pages"  # 传入测试文档标识。
        )  # 结束切分调用。

        parent_pages = [p.page_start for p in result.parents]  # 收集所有父块的起始页码。
        child_pages = [c.page for c in result.children]  # 收集所有子块的页码。
        assert parent_pages[0] == 1  # 首父块起于第 1 页。
        assert max(parent_pages) > 1  # 后续父块页码递增，不再全部停留在第 1 页。
        assert parent_pages == sorted(parent_pages)  # 父块页码按原文顺序单调非递减。
        assert set(child_pages) == {1, 2, 3, 4, 5}  # 确认子块覆盖全部五个真实页码。
        for child in result.children:  # 核对每个子块页码与其首句所写页号一致。
            assert f"第{child.page}页" in child.text  # 确认子块页码精确匹配自身内容所在页。


class TestHelpers:  # 定义 TestHelpers 类型。
    def test_cosine_of_identical_vectors_is_one(self):  # 验证相同非零向量的余弦相似度为一。
        assert _cosine([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)  # 确认计算余弦相似度的结果等于approx的结果。

    def test_cosine_of_orthogonal_vectors_is_zero(self):  # 验证正交向量的余弦相似度为零。
        assert _cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)  # 确认计算余弦相似度的结果等于approx的结果。

    def test_cosine_handles_zero_vector(self):  # 验证零向量输入得到有效结果。
        assert _cosine([0.0, 0.0], [1.0, 0.0]) == 0.0  # 确认计算余弦相似度的结果等于0.0。

    def test_percentile_of_empty_is_zero(self):  # 验证空序列的百分位值为零。
        assert _percentile([], 90) == 0.0  # 确认计算百分位数的结果等于0.0。

    def test_percentile_selects_high_value(self):  # 验证高百分位得到较大的观测值。
        values = [0.1, 0.2, 0.3, 0.4, 0.5]  # 将值列表设为列表。
        assert _percentile(values, 100) == 0.5  # 确认计算百分位数的结果等于0.5。
        assert _percentile(values, 0) == 0.1  # 确认计算百分位数的结果等于0.1。


def test_empty_document_produces_nothing():  # 验证空文档不会产生分块。
    result = _chunker().chunk(_document(), "doc1")  # 将结果设为片段的结果。

    assert result.parents == []  # 确认父块列表等于空列表。
    assert result.children == []  # 确认子块列表等于空列表。

def test_paragraph_splitter_does_not_beat_sentence_splitter_when_both_fit():  # 回归测试覆盖无空行的连续段落。
    """回归测试覆盖无空行的连续段落。比较分句和分段边界，防止在单词中间截断并丢失后文。"""
    text = ". ".join(f"Sentence number {i}" for i in range(80)) + "."  # 将文本设为拼接后的从指定的下标范围中提取的各项加上“.”。
    document = _document(_segment(text))  # 将文档设为文档的结果。

    result = _chunker(parent_max_chars=300).chunk(document, "doc1")  # 将结果设为片段的结果。

    for parent in result.parents:  # 遍历父块列表，逐项取得父块。
        stripped = parent.text.rstrip()  # 将去除首尾空白的文本设为rstrip的结果。
        assert stripped[-1] in ".!?。！？", f"cut mid-sentence: ...{stripped[-25:]!r}"  # 确认“.!?。！？”包含去除首尾空白的文本中对应的项。
