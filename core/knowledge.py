"""信息闸门（M4）。

职责：
- 把 `knowledge` 行切成「该角色知道 / 不知道」两份；
- 校验一轮文本有没有泄漏服务端才知道的事实（3-gram 命中即拒；
  2-gram 会把「都可」这种人名当成泄漏，真实 P2 会误杀）；
- 应用 `reveals`：把事实扩散给全部在场者（见证者 = present），写回
  `knowledge.known_by_json`。

约定：
- SQL 只在 `core/store.py`；本模块只调用 Store 方法。
- `unknown_facts` 只在服务端做校验，绝不进 P2 prompt。
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Sequence

from core.models import Knowledge
from core.store import Store


class KnowledgeError(RuntimeError):
    """reveals 非法或事实传播失败。"""


# n-gram 匹配前去掉标点/空白，避免「王羽，」和「王羽」算两种写法。
_PUNCT = re.compile(
    r"[\s，。！？、；：“”‘’（）《》〈〉【】…—\-·,.!?;:\"'()\[\]{}<>/\\|~`]+"
)

# 纯虚词组成的 n-gram 不作为泄漏证据，避免误报。
_STOP_CHARS = set(
    "的了是在我你他她它都也就不能有和与把被给对这那个吗呢吧啊呀么着过地得很再又还只才而并且或"
)


def _is_stop_ngram(gram: str) -> bool:
    return bool(gram) and all(char in _STOP_CHARS for char in gram)


def _clean(text: str) -> str:
    return _PUNCT.sub("", text or "")


NGRAM_SIZE = 3


def _ngrams(text: str, n: int = NGRAM_SIZE) -> set[str]:
    cleaned = _clean(text)
    if len(cleaned) <= n:
        return {cleaned} if cleaned else set()
    return {cleaned[i : i + n] for i in range(len(cleaned) - n + 1)}


def known_map(knowledge: Iterable[Knowledge]) -> dict[int, set[str]]:
    """{knowledge.id: {知道的人}}。没有 id 的行跳过。"""
    result: dict[int, set[str]] = {}
    for item in knowledge:
        if item.id is None:
            continue
        result[int(item.id)] = set(item.known_by)
    return result


def known_facts(knowledge: Iterable[Knowledge], name: str) -> list[dict[str, Any]]:
    """该角色已知的事实（带 id，供 prompt 使用）。"""
    facts: list[dict[str, Any]] = []
    for item in knowledge:
        if name in item.known_by:
            facts.append({"id": item.id, "fact": item.fact})
    return facts


def unknown_facts(knowledge: Iterable[Knowledge], name: str) -> list[dict[str, Any]]:
    """该角色不知道的事实；只用于服务端校验，绝不进 prompt。"""
    facts: list[dict[str, Any]] = []
    for item in knowledge:
        if name not in item.known_by:
            facts.append({"id": item.id, "fact": item.fact})
    return facts


def validate_no_leak(
    text: str,
    unknown: Sequence[dict[str, Any]],
    *,
    speaker: str | None = None,
    names: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """检查 text 是否命中 unknown fact 的 n-gram（默认 3）。

    返回命中列表 `[{"id", "fact", "ngram"}]`；空列表表示没泄漏。
    这是确定性校验：不做语义理解，只挡「把不知道的事说出口」。

    `names` 是角色名：名字是公共信息，不能因为事实里写了名字，
    就把「孔乙己」这种称呼当成秘密。生成 n-gram 前先把角色名从事实里剥掉。
    """
    if not text:
        return []
    haystack = _clean(text)
    if not haystack:
        return []
    cleaned_names = sorted(
        {_clean(str(name)) for name in names if str(name or "").strip()},
        key=len,
        reverse=True,
    )
    hits: list[dict[str, Any]] = []
    for fact in unknown:
        fact_text = _clean(str(fact.get("fact") or ""))
        for name in cleaned_names:
            fact_text = fact_text.replace(name, "")
        for gram in _ngrams(fact_text):
            if gram and not _is_stop_ngram(gram) and gram in haystack:
                hits.append(
                    {
                        "id": fact.get("id"),
                        "fact": fact.get("fact"),
                        "ngram": gram,
                        "speaker": speaker,
                    }
                )
                break
    return hits


def _reveal_id(item: Any) -> int | None:
    if isinstance(item, bool):
        return None
    if isinstance(item, int):
        return item
    if isinstance(item, dict):
        value = item.get("knowledge_id", item.get("id"))
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def apply_reveals(
    store: Store,
    beat_id: int,
    speaker_name: str,
    present_names: Sequence[str],
    reveals: Sequence[Any],
    *,
    source_turn_id: int | None = None,
) -> list[Knowledge]:
    """把 speaker 主动说破的事实扩散给全部在场者。

    - reveals 里的 id 必须存在、speaker 必须知道、且不能是全员已知；
    - 见证者 = present_names；
    - 任何一条不合法都抛 `KnowledgeError`，调用方负责回滚事务。
    """
    if not reveals:
        return []

    present = list(dict.fromkeys(present_names))
    if speaker_name not in present:
        raise KnowledgeError(f"说话人 {speaker_name} 不在场")

    rows = {item.id: item for item in store.list_knowledge(beat_id)}
    updated: list[Knowledge] = []
    seen: set[int] = set()
    for raw in reveals:
        kid = _reveal_id(raw)
        if kid is None:
            raise KnowledgeError(f"reveals 项不是 knowledge.id: {raw!r}")
        if kid in seen:
            continue
        seen.add(kid)
        row = rows.get(kid)
        if row is None:
            raise KnowledgeError(f"reveals 指向不存在的 knowledge: {kid}")
        if speaker_name not in row.known_by:
            raise KnowledgeError(f"说话人 {speaker_name} 并不知道事实 {kid}")
        known = set(row.known_by)
        if known >= set(present):
            raise KnowledgeError(f"事实 {kid} 已是在场者全员已知，不能 reveal")
        merged = list(row.known_by) + [
            name for name in present if name not in known
        ]
        changes: dict[str, Any] = {"known_by": merged}
        if source_turn_id is not None:
            changes["source_turn_id"] = source_turn_id
        updated.append(store.update_knowledge(kid, **changes))

    return updated
