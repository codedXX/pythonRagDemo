"""用 markdown-it-py 识别顶层块，保留原文及其所属章节。"""

from markdown_it import MarkdownIt  # 引入按 CommonMark 规则识别 Markdown 结构的解析器。

from rag_demo.parsers.base import ParsedDocument, SegmentKind, StructuralSegment  # 使用入库流程共用的文档、片段类别和片段类型。


# 让链接定义也带上源行范围，保留文档中可用于检索的链接目标。
_PARSER = MarkdownIt("commonmark", {"inline_definitions": True}).enable("table")  # 以 CommonMark 为基础启用表格规则，并让链接定义生成独立节点。


def parse_markdown(name: str, content: bytes) -> ParsedDocument:  # 将上传文件的字节内容解析成带章节路径的文档片段。
    text = content.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")  # 用 UTF-8 解码，替换无效字节，并统一三种常见换行符。
    lines = text.split("\n")  # 按统一后的换行符拆分原文，供后续按行号切片。
    tokens = _PARSER.parse(text)  # 解析整篇文档，取得带嵌套层级和源行范围的节点序列。
    headings: list[tuple[int, str]] = []  # 按从浅到深的顺序保存当前章节各级标题的深度和文字。
    segments: list[StructuralSegment] = []  # 按源文档顺序收集将交给分块器的片段。

    for index, token in enumerate(tokens):  # 遍历节点时保留序号，以便在标题处读取紧随其后的文字。
        if token.level != 0 or token.map is None or token.type == "hr":  # 只收录有源行范围的顶层内容块，水平线仅作分隔。
            continue  # 嵌套内容随顶层块一起保留。

        depth = int(token.tag[1:]) if token.type == "heading_open" else 0  # 标题用 h1 至 h6 的级别，正文用零。
        if depth:  # 只有顶层标题会切换当前章节。
            while headings and headings[-1][0] >= depth:  # 同级新标题会替换旧标题，更浅的新标题还会结束原有子节。
                headings.pop()  # 从路径末端移除已经结束的章节。
            title = tokens[index + 1].content.strip()  # 读取标题正文并去掉首尾空白，作为路径中的章节名称。
            if title:  # 只将有文字的标题加入章节路径。
                headings.append((depth, title))  # 将本节的深度和名称接在仍然有效的父级路径之后。

        start, end = token.map  # 取得块的起始行和结束边界，结束边界指向块后的第一行。
        segment = StructuralSegment(  # 将当前块及其章节归属保存为分块器使用的片段。
            text="\n".join(lines[start:end]),  # 直接截取块原文，保留围栏、缩进和表格标记。
            kind=SegmentKind.HEADING if depth else SegmentKind.PARAGRAPH,  # 顶层标题单列，其余块统一归为正文。
            depth=depth,  # 记录当前块的标题级别。
            heading_path=tuple(title for _, title in headings),  # 复制当前路径，供分块和引用使用。
        )  # 完成当前片段的构造。
        segments.append(segment)  # 按原文顺序收集片段。

    return ParsedDocument(  # 将解析结果组装为入库流程使用的文档对象。
        name=name,  # 保留上传文件名供引用来源使用。
        segments=segments,  # 传递按原文顺序生成的结构片段。
        page_count=1,  # 按项目约定将 Markdown 文档计为一页。
        char_count=sum(len(segment.text) for segment in segments),  # 累加实际保留的片段文本长度作为文档字符数。
        metadata={"format": "markdown"},  # 标记源格式，便于下游识别 Markdown 文档。
    )  # 返回包含片段及统计信息的文档。
