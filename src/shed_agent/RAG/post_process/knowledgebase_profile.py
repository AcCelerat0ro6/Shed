"""可选的知识库整体描述与统计画像刷新模块。

本模块仅向对话模型提供知识库的聚合统计信息与均匀抽样画像（文献标题、一句话要点与典型问题），
绝不发送任何文献正文，兼顾成本控制、数据隐私与文献库宏观概览质量：
1. **防抖调度入口**（``request_knowledge_base_profile_refresh``）：按 ``PROFILE_DEBOUNCE``
   时间窗口通过队列 ``enqueue_unique`` 去重延迟触发，显式 ``force=True`` 则立即入队；
2. **增量变更检测与刷新执行**（``process_knowledge_base_profile``）：基于有序文献指纹计算
   SHA-256 ``aggregate_hash``，库内容未变且已有 ``ready`` 画像时直接跳过模型调用；生成失败时
   保留上次可用描述并仅写入脱敏异常类名；
3. **聚合与提示词渲染**（``build_profile_aggregate`` / ``render_profile_aggregate``）：统计文件类型、
   顶层目录、标签、文档类型与高频主题，并按主题轮询抽样最多 40 条代表性问题，结合同目录
   ``generate_kb_description.yaml`` 模板渲染提示词。
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from functools import cache
from importlib.resources import files
from itertools import chain, zip_longest
from time import time

import yaml

from ..chat_pipeline.qa_config import language_name
from ..indexing.chunk_tasks import QueuedTask, WorkerQueue
from ..ingest.knowledge_process_config import KnowledgeBase
from ..prompts import _render
from ..type.qa import ChatMessage
from .post_process_content import compact, completion_budget, normalize_list, parse_model_object, topic_key
from .post_process_models import (
    KB_PROFILE,
    PROFILE_DEBOUNCE,
    ROUTES,
    KnowledgeBaseProfilePayload,
    PostProcessKnowledgeBase,
    PostProcessKnowledgeBaseRepository,
    PostProcessModelService,
    PostProcessRepository,
)


# ---------------------------------------------------------------------------
# 1. 公开刷新执行、防抖调度与画像聚合渲染入口
# ---------------------------------------------------------------------------
async def process_knowledge_base_profile(
    payload: KnowledgeBaseProfilePayload, kb: KnowledgeBase, repo: PostProcessRepository,
    kb_repo: PostProcessKnowledgeBaseRepository, models: PostProcessModelService | None,
) -> None:
    """执行单次知识库画像聚合与 LLM 描述生成，并将结果回写至知识库 ``generated_profile``。"""
    if not isinstance(kb, PostProcessKnowledgeBase) or not _eligible(kb, payload.force):
        return
    agg = build_profile_aggregate(await repo.list_knowledge_profile_rows(kb.id))
    data = dict(stats=agg["stats"], aggregate_hash=agg["hash"], generated_at=datetime.now(timezone.utc).isoformat())
    if not agg["stats"]["document_count"]:
        await kb_repo.update_generated_profile(kb.id, dict(data, status="empty"))
        return
    old = await kb_repo.get_generated_profile(kb.id) or {}
    if not payload.force and old.get("status") == "ready" and old.get("aggregate_hash") == agg["hash"]:
        return
    model_id = kb.profile_config.model_id.strip() or kb.summary_model_id.strip()
    try:
        if not model_id or not models:
            raise ValueError("no knowledge base description model")
        chat = await models.get_chat_model(model_id)
        custom = kb.profile_config.custom_instructions.strip()
        if custom:
            custom = "\n## Additional instructions from the knowledge base owner\n" + custom + "\n"
        system = _render(_profile_prompt(), {"language": language_name(payload.language), "custom_instructions": custom})
        content = "Knowledge base name: " + kb.name.strip() + "\n\n" + render_profile_aggregate(agg)
        response = await chat.chat(
            [ChatMessage(role="system", content=system), ChatMessage(role="user", content=content)],
            temperature=0.2, max_tokens=completion_budget("KNOWLEDGE_BASE_PROFILE_MAX_TOKENS"), thinking=False,
        )
        result = parse_model_object(response.content)
        gist = compact(result.get("gist", ""), 300)
        if not gist:
            raise ValueError("missing knowledge base gist")
        data.update(gist=gist, topics=normalize_list(result.get("topics") or [], 10),
                    typical_questions=normalize_list(result.get("typical_questions") or [], 5, questions=True),
                    status="ready", model_id=model_id)
    except Exception as exc:
        # 保留上次可用的描述，避免把服务端响应或密钥写入诊断字段。
        old.update(status="failed", error=type(exc).__name__, stats=agg["stats"])
        await kb_repo.update_generated_profile(kb.id, old)
        if model_id:
            raise
        return
    await kb_repo.update_generated_profile(kb.id, data)


async def request_knowledge_base_profile_refresh(
    queue: WorkerQueue | None, kb: KnowledgeBase, language: str, *, force: bool = False,
) -> None:
    """为符合条件的非临时文档库投递知识库描述刷新任务（默认按 30 秒时间桶去重防抖）。"""
    if queue is None or not _eligible(kb, force):
        return
    payload = KnowledgeBaseProfilePayload(knowledge_base_id=kb.id, language=language, force=force)
    task = QueuedTask(KB_PROFILE, ROUTES[KB_PROFILE], json.dumps(asdict(payload)).encode(),
                      max_retry=2, timeout_seconds=300)
    if force:
        await queue.enqueue(task)
    else:
        key = f"kb-profile:{kb.id}:{int(time()) // PROFILE_DEBOUNCE}"
        await queue.enqueue_unique(task, key, PROFILE_DEBOUNCE)


def build_profile_aggregate(rows: list[dict]) -> dict:
    """对库内全部已启用文献的元数据与单篇画像行执行聚合统计、均匀抽样与确定性指纹哈希。"""
    types, tags, topics, doc_types = Counter(), Counter(), Counter(), Counter()
    dates, titles, gists, extra, fingerprints = [], [], [], [], []
    folders, topic_names, type_names = set(), {}, {}
    questions = defaultdict(list)
    profiled = 0
    for row in rows:
        title = (row["title"] or "").strip() or (row["file_name"] or "").strip()
        if title:
            titles.append(title)
        if ft := (row["file_type"] or "").strip().removeprefix(".").lower():
            types[ft] += 1
        if folder := (row["folder_path"] or "").strip().strip("/").partition("/")[0]:
            folders.add(folder)
        if row["created_at"]:
            dates.append(row["created_at"])
        raw_tags = row["tags"]
        names = sorted(t.strip() for t in raw_tags if isinstance(t, str) and t.strip()) if isinstance(raw_tags, list) else []
        tags.update(" ".join(t.split()) for t in names)
        fp = [row["id"], title, ",".join(names)]
        profile = row["profile"]
        if profile and any(profile.values()):
            profiled += 1
            gist, dt = profile.get("gist", ""), profile.get("doc_type", "")
            q, keywords = profile.get("typical_question", ""), profile.get("topics", [])
            fp.extend([gist, ",".join(keywords), dt, q])
            if gist:
                gists.append(gist)
            if dt:
                doc_types[type_names.setdefault(topic_key(dt), dt)] += 1
            for topic in keywords:
                if key := topic_key(topic):
                    topic_names.setdefault(key, topic)
                    topics[key] += 1
                    if q:
                        questions[key].append(q)
                        q = ""
            if q:
                extra.append(q)
        fingerprints.append("|".join(fp))

    order = topics.most_common()
    rounds = zip_longest(*(questions[key] for key, _ in order))
    samples = {}
    for q in chain(chain.from_iterable(rounds), extra):
        if q:
            samples.setdefault(q.lower(), q)
        if len(samples) == 40:
            break
    stats = dict(document_count=len(rows), profiled_count=profiled, file_types=_counts(types),
                 tags=_counts(tags, 30), folders=sorted(folders)[:20], doc_types=_counts(doc_types, 10),
                 raw_topics=[dict(name=topic_names[key], count=n) for key, n in order[:30]])
    if dates:
        stats.update(earliest_at=min(dates).isoformat(), latest_at=max(dates).isoformat())
    digest = hashlib.sha256()
    for fp in sorted(fingerprints):
        digest.update(fp.encode() + b"\0")
    return dict(stats=stats, sample_titles=_spread(titles, 60), sample_gists=_spread(gists, 20),
                sample_questions=list(samples.values()), hash=digest.hexdigest())


def render_profile_aggregate(aggregate: dict) -> str:
    """将聚合统计与抽样结果格式化为供 LLM 消费的 ``<aggregate>...</aggregate>`` 文本块。"""
    stats = aggregate["stats"]
    total, profiled = stats["document_count"], stats["profiled_count"]
    lines = ["<aggregate>", f"Documents: {total} (with document profile: {profiled})"]
    if "earliest_at" in stats:
        lines.append(f"Added between: {stats['earliest_at'][:10]} and {stats['latest_at'][:10]}")
    for field, label in (
        ("file_types", "File types"), ("folders", "Top-level folders"), ("doc_types", "Document types"),
        ("tags", "Tags (documents per tag)"), ("raw_topics", "Raw topic keywords (documents mentioning each; merge synonyms)"),
    ):
        if items := stats[field]:
            values = items if field == "folders" else [f"{v['name']} ({v['count']})" for v in items]
            lines.append(label + ": " + ", ".join(values))
    for field, label, size in (
        ("sample_titles", "Sample titles", total), ("sample_gists", "Sample one-line gists", profiled),
        ("sample_questions", "Sample questions documents answer", profiled),
    ):
        if items := aggregate[field]:
            more = f" (showing {len(items)} of {size})" if size > len(items) else ""
            lines.append(label + more + ":")
            lines.extend("- " + v for v in items)
    return "\n".join([*lines, "</aggregate>"])


# ---------------------------------------------------------------------------
# 2. 内部提示词加载、资格判定与统计抽样辅助
# ---------------------------------------------------------------------------
@cache
def _profile_prompt() -> str:
    """懒加载并缓存同包内 ``generate_kb_description.yaml`` 中的知识库描述系统提示词模板。"""
    resource = files(__package__).joinpath("generate_kb_description.yaml")
    return yaml.safe_load(resource.read_text(encoding="utf-8"))["templates"][0]["content"]


def _eligible(kb: KnowledgeBase, force: bool) -> bool:
    """判断知识库是否为启用了画像刷新（或被强制刷新）的非临时文档库。"""
    return (isinstance(kb, PostProcessKnowledgeBase) and bool(kb.id) and kb.knowledge_base_type == "document"
            and not kb.is_temporary and (force or kb.profile_config.enabled))


def _spread(items: list[str], limit: int) -> list[str]:
    """在全列表中按等步长均匀抽取至多 ``limit`` 条样本，兼顾早期与近期入库文献。"""
    if len(items) <= limit:
        return items
    return [items[int(i * (len(items) / limit))] for i in range(limit)]


def _counts(counts: Counter, limit: int | None = None) -> list[dict]:
    """按频次降序、名称字典序升序输出统计计数列表。"""
    pairs = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[:limit]
    return [{"name": name, "count": n} for name, n in pairs]
