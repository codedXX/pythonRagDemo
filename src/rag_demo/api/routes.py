"""提供问答、文档管理和依赖检查接口。

问答流先发送来源，方便用户在等待首段回答时查看命中的文档。上传接口按提交顺序返回导入结果，健康接口返回各依赖的状态。响应中应避免包含供应商凭据和上游地址。"""

from __future__ import annotations  # 延后解析类型注解，允许引用尚未定义的类型。

import json  # 引入结构化数据的编解码工具。
import logging  # 引入日志模块。
from typing import Any  # 从 typing 导入任意类型。

from fastapi import APIRouter, File, HTTPException, Request, UploadFile  # 从 fastapi 引入本模块使用的类型和工具。
from fastapi.responses import StreamingResponse  # 从 fastapi.responses 导入流式响应。

from rag_demo.api.services import Services, iter_sse  # 从 rag_demo.api.services 引入本模块使用的类型和工具。
from rag_demo.errors import ProviderError  # 从 rag_demo.errors 导入供应商异常。
from rag_demo.generation.answer import describe_generation_error  # 从 rag_demo.generation.answer 引入本模块使用的类型和工具。
from rag_demo.retrieval.hybrid import Context  # 从 rag_demo.retrieval.hybrid 导入引用上下文。

logger = logging.getLogger(__name__)  # 将日志记录器设为获取当前模块的日志记录器的结果。
router = APIRouter()  # 创建文档、问答和状态接口共用的路由器。


def _services(request: Request) -> Services:  # 取得该请求所在应用的共享服务。
    return request.app.state.services  # 从应用状态中读取初始化时保存的服务对象。


def _sse(event: str, payload: dict[str, Any]) -> str:  # 把事件名和结构化载荷编码为一帧推送事件。
    return next(iter_sse(event, json.dumps(payload, ensure_ascii=False)))  # 保留中文序列化载荷，并取出编码好的事件帧。


def _context_payload(context: Context, index: int) -> dict[str, Any]:  # 将一个检索上下文转换为客户端可展示的引用信息。
    return {  # 返回字段映射。
        "index": index,  # 为正文中的引用保留对应编号。
        "source": context.source_name,  # 填入来源字段。
        "page": context.page,  # 填入页码字段。
        "breadcrumb": context.breadcrumb,  # 填入标题路径字段。
        "matched_text": context.matched_text,  # 提供实际命中的子块文本作为来源摘要。
        "score": round(context.rerank_score, 4) if context.rerank_score is not None else None,  # 有重排分数时保留四位小数，没有时返回空值。
    }  # 结束本组字段。


@router.get("/api/health")  # 把下方处理函数绑定到 GET 路由。
def health(request: Request) -> dict[str, Any]:  # 报告各项依赖的状态和知识库大小。
    """报告各项依赖的状态和知识库大小。"""
    services = _services(request)  # 取出此应用的服务以读取自检和知识库状态。
    report = services.selfcheck  # 将报告设为自检。
    payload: dict[str, Any] = {  # 将载荷设为字段映射。
        "healthy": report.healthy if report else None,  # 尚无自检报告时保留未知状态。
        "dimension": services.dimension,  # 填入向量维度字段。
        "embedding_model": services.settings.embedding.model,  # 填入向量模型名字段。
        "documents": 0,  # 先提供默认文档数，稍后从登记表填充。
        "units": services.lexical.size,  # 统计当前关键词索引中的有效条目数。
        "dependencies": [d.as_dict() for d in report.dependencies] if report else [],  # 有报告时逐项导出依赖状态，否则返回空列表。
    }  # 结束本组字段。
    try:  # 在此捕获后续操作可能产生的异常。
        payload["documents"] = len(services.registry.list_usable())  # 只将可用于问答的登记记录计入可用文档数。
        payload["documents_failed"] = len(  # 单独计算未处于可用状态的文档条数。
            [d for d in services.registry.list_documents() if not d.usable]  # 从所有登记记录中过滤出不可用项。
        )  # 结束当前多行表达式。
    except Exception as error:  # pragma: no cover  # 防御性处理。
        payload["registry_error"] = str(error)  # 将载荷中的registry_error设为错误的字符串形式。
    return payload  # 返回载荷。


@router.get("/api/docs")  # 把下方处理函数绑定到 GET 路由。
def list_documents(request: Request) -> dict[str, Any]:  # 定义列出登记文档的处理逻辑。
    services = _services(request)  # 将服务组件设为共享服务的结果。
    return {  # 返回字段映射。
        "documents": [record.as_dict() for record in services.registry.list_documents()]  # 将登记记录逐项转换为供文档列表使用的字典。
    }  # 结束本组字段。


@router.delete("/api/docs/{doc_id}")  # 把下方处理函数绑定到 DELETE 路由。
def delete_document(doc_id: str, request: Request) -> dict[str, Any]:  # 定义删除文档的处理逻辑。
    services = _services(request)  # 将服务组件设为共享服务的结果。
    from rag_demo.ingestion import remove_document  # 从 rag_demo.ingestion 导入清除文档及片段。

    try:  # 在此捕获后续操作可能产生的异常。
        removed = remove_document(doc_id, services.store, services.registry)  # 将已删除项设为清除文档及片段的结果。
    except Exception as error:  # 捕获通用异常。
        raise HTTPException(status_code=500, detail=f"could not remove document: {error}") from error  # 向上抛出接口异常。

    if not removed:  # 当已删除项为空或未启用时进入此分支。
        raise HTTPException(status_code=404, detail="no such document")  # 向上抛出接口异常。

    # 删除已生效；重建关键词索引以移除过期条目，即使重建失败也应保留删除成功的结果。
    try:  # 在此捕获后续操作可能产生的异常。
        services.refresh_lexical_index()  # 刷新关键词索引。
    except Exception as error:  # pragma: no cover  # 防御性处理。
        logger.warning("lexical index refresh failed after delete: %s", error)  # 记录警告。
    return {"removed": doc_id}  # 返回字段映射。


@router.post("/api/docs")  # 把下方处理函数绑定到 POST 路由。
def upload_documents(request: Request, files: list[UploadFile] = File(...)):  # 接收同一表单中的多个文件并按提交顺序返回结果。
    """按提交顺序导入文件，每份文件返回一个最终结果。"""
    services = request.app.state.services  # 从当前应用取得入库服务。
    max_mb = services.settings.storage.max_upload_mb  # 读取单个文件允许上传的大小，单位为 MB。
    limit = max_mb * 1024 * 1024  # 换算为字节，与读取到的内容长度比较。
    results = []  # 按上传顺序收集每个文件的处理结果。
    for upload in files:  # 逐个导入表单中的文件。
        name = upload.filename or "unnamed"  # 保留文件名供入库与前端展示，缺省时使用占位名。
        try:  # 单独处理每个文件的读取和导入错误。
            content = upload.file.read(limit + 1)  # 多读一个字节即可识别超限文件。
            if len(content) > limit:  # 检查文件是否超过配置上限。
                raise ValueError(f"file exceeds the {max_mb} MB limit")  # 在错误信息中给出允许的最大大小。
            services.ensure_collections()  # 在写入前确认存储集合已就绪。
            result = services.pipeline.ingest(name, content)  # 将文件内容交给解析与入库流程。
        except Exception as error:  # 将单个文件的失败转成对应的结果项。
            results.append({"name": name, "status": "failed", "error": str(error)})  # 保留文件名和具体错误供前端显示。
            continue  # 继续处理本批次其余文件。

        try:  # 成功入库后尝试更新关键词召回数据。
            services.refresh_lexical_index()  # 用最新可用片段重建关键词索引。
        except Exception as error:  # 单独处理索引刷新失败。
            logger.warning("lexical index refresh failed: %s", error)  # 记录刷新失败原因供排查。
        results.append({  # 按接口格式组装该文件的成功结果。
            "name": name,  # 返回原始文件名。
            "status": "ok",  # 标明该文件已成功导入。
            "doc_id": result.doc_id,  # 返回登记表中的文档标识。
            "parents": result.parent_count,  # 返回用作上下文的父块数量。
            "children": result.child_count,  # 返回用于检索的子块数量。
            "duration": round(result.duration_seconds, 2),  # 以秒为单位返回耗时并保留两位小数。
        })  # 把成功结果追加到本批次列表。
    return {"results": results}  # 一次返回与上传文件顺序对应的全部结果。


@router.post("/api/chat")  # 把下方处理函数绑定到 POST 路由。
async def chat(request: Request):  # 处理提问，先推送来源，再逐段推送回答。
    """处理提问，先推送来源，再逐段推送回答。"""
    services = _services(request)  # 将服务组件设为共享服务的结果。
    body = await request.json()  # 解析问答请求的结构化正文。

    question = (body.get("question") or "").strip()  # 读取问题并去除首尾空白，缺少字段时按空串处理。
    if not question:  # 当问题为空或未启用时进入此分支。
        raise HTTPException(status_code=400, detail="question is required")  # 向上抛出接口异常。

    history = body.get("history") or []  # 将对话历史设为正文中的对话历史或空列表。
    if not isinstance(history, list):  # 对话历史不属于列表类型时进入此分支。
        raise HTTPException(status_code=400, detail="history must be a list")  # 向上抛出接口异常。
    debug = bool(body.get("debug"))  # 读取用户是否要求显示调试详情。

    conversation = _to_conversation(services, history)  # 按配置的轮数上限将客户端历史恢复为对话对象。

    def stream_documents():  # 仅文档请求执行改写、检索和来源推送。
        yield _sse("status", {"stage": "rewriting"})  # 通知客户端进入问题改写阶段。

        query, rewritten = services.answerer.rewrite(question, conversation)  # 取得实际检索用问题及是否改写的标记。
        if rewritten:  # 当改写标记有效时进入此分支。
            yield _sse("rewritten", {"query": query})  # 只有改写已采用时才推送改写后的查询。

        yield _sse("status", {"stage": "retrieving"})  # 通知客户端已开始检索资料。
        try:  # 在此捕获后续操作可能产生的异常。
            outcome = services.retriever.retrieve(query)  # 使用改写或原始问题执行混合召回。
        except ProviderError as error:  # 捕获供应商异常。
            yield _sse("error", {"message": describe_retrieval_error(error)})  # 向客户端推送“error”事件。
            return  # 结束当前处理。
        except Exception as error:  # 捕获通用异常。
            logger.exception("retrieval failed")  # 记录异常及堆栈。
            yield _sse("error", {"message": f"Retrieval failed: {error}"})  # 向客户端推送“error”事件。
            return  # 结束当前处理。

        # 先发送检索来源，让用户在首段回答到达前就能看到依据。
        yield _sse(  # 向客户端推送“sources”事件。
            "sources",  # 使用检索来源事件名。
            {  # 开始构造字段映射。
                "sources": [  # 填入来源列表字段。
                    _context_payload(context, index)  # 把选中的上下文转换为带编号的来源记录。
                    for index, context in enumerate(outcome.contexts, start=1)  # 从一开始编号，使界面与提示词中的引用一致。
                ],  # 结束列表。
                "rerank_applied": outcome.rerank_applied,  # 填入是否采用重排字段。
                "rerank_error": outcome.rerank_error,  # 填入重排失败原因字段。
            },  # 结束本组字段。
        )  # 结束当前多行表达式。

        if debug:  # 当调试开关有效时进入此分支。
            yield _sse("debug", _diagnostics(outcome))  # 向请求了调试信息的客户端推送各阶段候选。

        pieces = services.answerer.stream_answer(question, outcome.contexts, conversation, knowledge_base_empty=outcome.knowledge_base_empty)  # 依据实际检索状态生成答案或缺少证据的提示。
        yield from stream_tokens(pieces, empty=not outcome.contexts)  # 沿用文档问答的空结果标记。

    def stream_tokens(pieces, *, empty: bool = False):  # 两条路径共用增量发送和截断处理。
        collected: list[str] = []  # 初始化已输出的回答片段为空列表。
        try:  # 在此捕获后续操作可能产生的异常。
            for piece in pieces:  # 转发本轮生成器给出的文本片段。
                collected.append(piece)  # 记下已交付片段，以便最后还原完整回答。
                yield _sse("token", {"text": piece})  # 有新文字即推送，减少客户端等待。
        except Exception as error:  # 捕获通用异常。
            # 通知客户端回答中途截断，以便区分正常结束和生成失败。
            message = describe_generation_error(error)  # 将消息设为整理生成错误提示的结果。
            yield _sse("error", {"message": message, "truncated": True})  # 向客户端推送“error”事件。
            yield _sse("done", {"answer": "".join(collected), "truncated": True})  # 将已经交付的部分回答和截断标记一起返回。
            return  # 结束当前处理。

        answer = "".join(collected)  # 按到达顺序拼出最终回答。
        done = {"answer": answer, "truncated": False}  # 保存正常结束时的完整回答。
        if empty:  # 空标记只用于文档检索成功但缺少证据的情况。
            done["empty"] = True  # 兼容客户端原有空结果处理。
        yield _sse("done", done)  # 通知客户端结束本轮。

    def stream():  # 在访问任何检索服务之前选择本轮回答路径。
        try:  # 将分类阶段的供应商错误映射成客户端可读的事件。
            needs_documents = services.answerer.needs_documents(question, conversation)  # 按原始提问和近期历史判断意图。
        except ProviderError as error:  # 分类失败时保留生成服务的实际错误原因。
            yield _sse("error", {"message": describe_generation_error(error)})  # 告知客户端本轮无法开始。
            return  # 分类失败后停止处理。
        if needs_documents:  # 依赖私有资料时保留检索和引用。
            yield from stream_documents()  # 推送文档专用事件及回答。
            return  # 文档问答完成后结束本轮。
        yield _sse("sources", {"sources": [], "rerank_applied": False, "rerank_error": None})  # 普通回复没有文档来源。
        yield from stream_tokens(services.answerer.stream_general(question, conversation))  # 使用原问直接生成多轮回复。

    return StreamingResponse(  # 返回流式响应的结果。
        stream(),  # 使用问答事件生成器作为持续输出的响应正文。
        media_type="text/event-stream",  # 传入响应内容类型参数。
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},  # 关闭缓存与代理缓冲，避免回答片段积压。
    )  # 结束当前多行表达式。


def _to_conversation(services: Services, history: list) -> Any:  # 根据客户端传来的记录恢复对话历史。
    """根据客户端传来的记录恢复对话历史；服务端无需保存会话。"""
    from rag_demo.generation.answer import Conversation  # 从 rag_demo.generation.answer 导入对话历史。

    conversation = Conversation(max_turns=services.settings.llm.history_turns)  # 建立具有配置中轮数上限的历史容器。
    for item in history:  # 遍历对话历史，逐项取得条目。
        if not isinstance(item, dict):  # 条目不属于字典类型时进入此分支。
            continue  # 跳过本项，继续处理下一项。
        question = str(item.get("question", "")).strip()  # 将问题设为清理首尾空白后的条目中的问题的字符串形式。
        answer = str(item.get("answer", "")).strip()  # 将回答设为清理首尾空白后的条目中的回答的字符串形式。
        if question and answer:  # 只保留提问与回答都非空的一轮。
            conversation.append(question, answer)  # 将问题加入对话历史。
    return conversation  # 返回对话历史。


def describe_retrieval_error(error: Exception) -> str:  # 将检索错误转成可操作的提示，引导用户检查发生故障的检索环节。
    """将检索错误转成可操作的提示，引导用户检查发生故障的检索环节。"""
    from rag_demo.errors import ConfigurationIssue, ContractMismatch, Unavailable  # 从 rag_demo.errors 引入本模块使用的类型和工具。

    if isinstance(error, ConfigurationIssue):  # 当错误属于供应商配置异常类型时进入此分支。
        return f"Retrieval is misconfigured: {error.message}"  # 返回格式化文本。
    if isinstance(error, Unavailable):  # 当错误属于服务不可达异常类型时进入此分支。
        return f"A retrieval dependency is unreachable: {error.message}"  # 返回格式化文本。
    if isinstance(error, ContractMismatch):  # 当错误属于响应协议异常类型时进入此分支。
        return f"A retrieval dependency returned an unexpected response: {error.message}"  # 返回格式化文本。
    return f"Retrieval failed: {type(error).__name__}: {error}"  # 返回格式化文本。


def _diagnostics(outcome) -> dict[str, Any]:  # 构造各检索阶段的诊断信息，便于对比参数效果。
    """构造各检索阶段的诊断信息，便于对比参数效果。"""

    def summarise(candidates, limit=10):  # 定义summarise的处理逻辑。
        return [  # 返回从candidates的指定区间中提取的各项。
            {  # 开始构造字段映射。
                "id": candidate.id,  # 填入标识字段。
                "parent_id": candidate.parent_id,  # 填入所属父块标识字段。
                "channels": candidate.channels,  # 填入命中通道字段。
                "dense_rank": candidate.dense_rank,  # 填入向量召回名次字段。
                "sparse_rank": candidate.sparse_rank,  # 填入关键词召回名次字段。
                "fused_rank": candidate.fused_rank,  # 填入融合名次字段。
                "fused_score": round(candidate.fused_score, 6),  # 填入融合分数字段。
                "rerank_rank": candidate.rerank_rank,  # 填入重排名次字段。
                "rerank_score": round(candidate.rerank_score, 6)  # 有效重排分数保留六位小数以便比较。
                if candidate.rerank_score is not None  # 按条件筛选或选择当前值。
                else None,  # 采用备用值。
                "preview": candidate.text[:120],  # 最多提供一百二十字符的候选正文预览。
            }  # 结束本组字段。
            for candidate in candidates[:limit]  # 逐项处理推导式中的候选项。
        ]  # 结束列表。

    return {  # 返回字段映射。
        "query": outcome.query,  # 填入查询字段。
        "dense": summarise(outcome.dense),  # 填入向量召回字段。
        "sparse": summarise(outcome.sparse),  # 填入关键词召回字段。
        "fused": summarise(outcome.fused),  # 填入融合结果字段。
        "reranked": summarise(outcome.reranked),  # 填入重排结果字段。
    }  # 结束本组字段。
