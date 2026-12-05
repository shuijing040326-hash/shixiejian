"""领域对象（v3 §6 的结构部分）。

M0 只做 dataclass + 结构校验；P0/P1/P2/P3 的语义判定在后续里程碑。
所有校验失败抛 ValidationError。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

TONES = ("日常", "喜剧", "紧张", "压抑", "杀意", "温情", "其他")
BEAT_STATUSES = ("parsed", "edited", "playing", "judged", "exported")
TAKE_STATUSES = ("queued", "running", "completed", "failed", "budget_exceeded")
VOICE_STATUSES = ("draft", "calibrating", "active", "archived")
LINE_TYPES = ("dialogue", "action", "narration", "thought", "reaction", "env")

# hard.goal / hard.evidence 的模糊词黑名单（v3 §6：拒绝模糊词）。
VAGUE_PATTERNS = (
    "尽量",
    "努力",
    "大概",
    "差不多",
    "适当",
    "合理",
    "自然",
    "氛围",
    "感觉",
    "情绪",
    "推进剧情",
    "更紧张",
    "冲突升级",
)

# anti_voice 不允许写成空泛的「不要 OOC」。
VAGUE_ANTI_VOICE = (
    "不要ooc",
    "不要 ooc",
    "别ooc",
    "别 ooc",
    "不ooc",
    "符合人设",
    "保持人设",
    "不要崩人设",
)


class ValidationError(ValueError):
    """领域对象结构不合法。"""


def now_iso() -> str:
    """UTC 时间戳（秒级，Z 结尾）。"""
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _fail(errors: list[str]) -> None:
    if errors:
        raise ValidationError("; ".join(errors))


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


@dataclass
class Project:
    id: int | None = None
    title: str = ""
    genre: str = ""
    pov_character_id: int | None = None
    active_voice_profile_id: int | None = None
    style: dict[str, Any] = field(default_factory=dict)
    created_at: str | None = None

    def validate(self) -> None:
        errors: list[str] = []
        if not _non_empty_str(self.title):
            errors.append("project.title 不能为空")
        if not isinstance(self.genre, str):
            errors.append("project.genre 必须是字符串")
        if not isinstance(self.style, dict):
            errors.append("project.style 必须是对象")
        for name in ("pov_character_id", "active_voice_profile_id"):
            value = getattr(self, name)
            if value is not None and not _is_int(value):
                errors.append(f"project.{name} 必须是整数或 null")
        _fail(errors)


@dataclass
class VoiceProfile:
    id: int | None = None
    project_id: int | None = None
    version: int = 1
    profile: dict[str, Any] = field(default_factory=dict)
    source: dict[str, Any] = field(default_factory=dict)
    calibration: dict[str, Any] = field(default_factory=dict)
    status: str = "draft"
    created_at: str | None = None

    def validate(
        self,
        characters: list[str] | None = None,
        source_text: str | None = None,
    ) -> None:
        errors: list[str] = []
        if not _is_int(self.project_id) or self.project_id <= 0:
            errors.append("voice_profile.project_id 必须是正整数")
        if not _is_int(self.version) or self.version <= 0:
            errors.append("voice_profile.version 必须是正整数")
        if self.status not in VOICE_STATUSES:
            errors.append(f"voice_profile.status 非法: {self.status!r}")
        for name in ("profile", "source", "calibration"):
            if not isinstance(getattr(self, name), dict):
                errors.append(f"voice_profile.{name} 必须是对象")
        _fail(errors)

        # 空 draft 允许存在（尚未提取）；一旦有内容或要 active，就按 §5.1 校验。
        if not self.profile and self.status != "active":
            return
        self._validate_profile_shape(source_text)
        if characters is not None:
            self.validate_coverage(characters)

    def _validate_profile_shape(self, source_text: str | None) -> None:
        errors: list[str] = []
        profile = self.profile
        author = profile.get("author")
        characters = profile.get("characters")

        if not isinstance(author, dict):
            errors.append("voice_profile.author 缺失")
            author = {}
        if not isinstance(characters, dict) or not characters:
            errors.append("voice_profile.characters 缺失或为空")
            characters = {}

        quotes = author.get("sample_quotes")
        if not isinstance(quotes, list) or len(quotes) < 2:
            errors.append("voice_profile.author.sample_quotes 至少 2 条")
        else:
            for idx, quote in enumerate(quotes):
                if not _non_empty_str(quote):
                    errors.append(f"author.sample_quotes[{idx}] 不能为空")
                elif source_text is not None and quote not in source_text:
                    errors.append(f"author.sample_quotes[{idx}] 不是原文子串")

        for name, voice in characters.items():
            if not _non_empty_str(name):
                errors.append("voice_profile.characters 的角色名不能为空")
                continue
            if not isinstance(voice, dict):
                errors.append(f"characters.{name} 必须是对象")
                continue
            self_ref = voice.get("self_reference")
            if not isinstance(self_ref, list) or len(self_ref) < 1:
                errors.append(f"characters.{name}.self_reference 至少 1 条")
            anti = voice.get("anti_voice")
            if not isinstance(anti, list) or len(anti) < 2:
                errors.append(f"characters.{name}.anti_voice 至少 2 条")
            else:
                for idx, item in enumerate(anti):
                    if not _non_empty_str(item):
                        errors.append(f"characters.{name}.anti_voice[{idx}] 不能为空")
                    elif item.strip().lower() in VAGUE_ANTI_VOICE:
                        errors.append(f"characters.{name}.anti_voice[{idx}] 过于空泛")
            examples = voice.get("examples")
            if not isinstance(examples, list) or len(examples) < 3:
                errors.append(f"characters.{name}.examples 至少 3 条")
            else:
                for idx, example in enumerate(examples):
                    if not _non_empty_str(example):
                        errors.append(f"characters.{name}.examples[{idx}] 不能为空")
                    elif source_text is not None and example not in source_text:
                        errors.append(f"characters.{name}.examples[{idx}] 不是原文子串")
            if not _non_empty_str(voice.get("thought_spoken_policy")):
                errors.append(f"characters.{name}.thought_spoken_policy 必填")

        _fail(errors)

    def validate_coverage(self, project_characters: list[str]) -> None:
        """active 前必须覆盖项目所有角色（单独提供，避免重复解析）。"""
        chars = self.profile.get("characters")
        if not isinstance(chars, dict):
            raise ValidationError("voice_profile.characters 缺失")
        missing = set(project_characters) - set(chars.keys())
        if missing:
            raise ValidationError(f"voice_profile 缺少角色: {', '.join(sorted(missing))}")


@dataclass
class Character:
    id: int | None = None
    project_id: int | None = None
    name: str = ""
    role: str = ""
    persona: str = ""
    secret: str = ""
    attitudes: dict[str, Any] = field(default_factory=dict)
    created_at: str | None = None

    def validate(self) -> None:
        errors: list[str] = []
        if not _is_int(self.project_id) or self.project_id <= 0:
            errors.append("character.project_id 必须是正整数")
        if not _non_empty_str(self.name):
            errors.append("character.name 不能为空")
        for name in ("role", "persona", "secret"):
            if not isinstance(getattr(self, name), str):
                errors.append(f"character.{name} 必须是字符串")
        if not isinstance(self.attitudes, dict):
            errors.append("character.attitudes 必须是对象")
        _fail(errors)


@dataclass
class Beat:
    id: int | None = None
    project_id: int | None = None
    seq: int = 1
    scene: dict[str, Any] = field(default_factory=dict)
    present: list[dict[str, Any]] = field(default_factory=list)
    focus: str = ""
    silent: list[str] = field(default_factory=list)
    tone: str = "日常"
    goals: list[Any] = field(default_factory=list)
    hard: list[dict[str, Any]] = field(default_factory=list)
    soft: list[Any] = field(default_factory=list)
    forbid: list[str] = field(default_factory=list)
    info_gap: list[dict[str, Any]] = field(default_factory=list)
    exit: str = ""
    target_len: int = 1200
    status: str = "parsed"
    parse_meta: dict[str, Any] = field(default_factory=dict)
    created_at: str | None = None

    def validate(self) -> None:
        errors: list[str] = []
        if not _is_int(self.project_id) or self.project_id <= 0:
            errors.append("beat.project_id 必须是正整数")
        if not _is_int(self.seq) or self.seq <= 0:
            errors.append("beat.seq 必须是正整数")
        if not isinstance(self.scene, dict):
            errors.append("beat.scene 必须是对象")
        if not isinstance(self.goals, list):
            errors.append("beat.goals 必须是数组")
        if not isinstance(self.soft, list):
            errors.append("beat.soft 必须是数组")
        if not isinstance(self.parse_meta, dict):
            errors.append("beat.parse_meta 必须是对象")
        if self.status not in BEAT_STATUSES:
            errors.append(f"beat.status 非法: {self.status!r}")
        if self.tone not in TONES:
            errors.append(f"beat.tone 非法: {self.tone!r}")
        if not _is_int(self.target_len) or self.target_len < 0:
            errors.append("beat.target_len 必须是非负整数")
        if not isinstance(self.exit, str):
            errors.append("beat.exit 必须是字符串")

        names: list[str] = []
        if not isinstance(self.present, list):
            errors.append("beat.present 必须是数组")
            self.present = []
        for idx, item in enumerate(self.present):
            if not isinstance(item, dict):
                errors.append(f"beat.present[{idx}] 必须是对象")
                continue
            name = item.get("name")
            goal = item.get("goal")
            if not _non_empty_str(name):
                errors.append(f"beat.present[{idx}].name 不能为空")
                continue
            if name in names:
                errors.append(f"beat.present 角色重复: {name}")
            names.append(name)
            if not _non_empty_str(goal):
                errors.append(f"beat.present[{idx}].goal 不能为空")
        if len(names) < 2:
            errors.append("beat.present 至少 2 人")

        if not isinstance(self.focus, str) or self.focus not in names:
            errors.append("beat.focus 必须在 present 中")

        silent_names: list[str] = []
        if not isinstance(self.silent, list):
            errors.append("beat.silent 必须是数组")
            self.silent = []
        for idx, name in enumerate(self.silent):
            if not _non_empty_str(name):
                errors.append(f"beat.silent[{idx}] 不能为空")
                continue
            if name not in names:
                errors.append(f"beat.silent 角色不在 present 中: {name}")
            if name in silent_names:
                errors.append(f"beat.silent 角色重复: {name}")
            silent_names.append(name)
        if self.focus in silent_names:
            errors.append("beat.focus 不能同时在 silent 中")

        if not isinstance(self.hard, list) or len(self.hard) != 1:
            errors.append("beat.hard 必须恰好 1 条")
        else:
            item = self.hard[0]
            if not isinstance(item, dict):
                errors.append("beat.hard[0] 必须是对象")
            else:
                for field_name in ("goal", "evidence"):
                    text = item.get(field_name)
                    if not _non_empty_str(text):
                        errors.append(f"beat.hard[0].{field_name} 不能为空")
                    else:
                        for word in VAGUE_PATTERNS:
                            if word in text:
                                errors.append(
                                    f"beat.hard[0].{field_name} 含模糊词: {word}"
                                )

        if not isinstance(self.forbid, list) or len(self.forbid) < 1:
            errors.append("beat.forbid 至少 1 条")
        else:
            for idx, item in enumerate(self.forbid):
                if not _non_empty_str(item):
                    errors.append(f"beat.forbid[{idx}] 不能为空")

        if not isinstance(self.info_gap, list) or len(self.info_gap) < 2:
            errors.append("beat.info_gap 至少 2 条")
        else:
            for idx, item in enumerate(self.info_gap):
                if not isinstance(item, dict):
                    errors.append(f"beat.info_gap[{idx}] 必须是对象")
                    continue
                if not _non_empty_str(item.get("fact")):
                    errors.append(f"beat.info_gap[{idx}].fact 不能为空")
                known_by = item.get("known_by")
                if not isinstance(known_by, list) or not known_by:
                    errors.append(f"beat.info_gap[{idx}].known_by 至少 1 人")
                    continue
                unknown = set(known_by) - set(names)
                if unknown:
                    errors.append(
                        f"beat.info_gap[{idx}].known_by 含不在场角色: {', '.join(sorted(unknown))}"
                    )
                if names and set(known_by) >= set(names):
                    errors.append(f"beat.info_gap[{idx}].known_by 不能是全部在场者")

        _fail(errors)


@dataclass
class Knowledge:
    id: int | None = None
    beat_id: int | None = None
    fact: str = ""
    known_by: list[str] = field(default_factory=list)
    source_turn_id: int | None = None
    created_at: str | None = None

    def validate(self) -> None:
        errors: list[str] = []
        if not _is_int(self.beat_id) or self.beat_id <= 0:
            errors.append("knowledge.beat_id 必须是正整数")
        if not _non_empty_str(self.fact):
            errors.append("knowledge.fact 不能为空")
        if not isinstance(self.known_by, list) or not self.known_by:
            errors.append("knowledge.known_by 至少 1 人")
        else:
            for idx, name in enumerate(self.known_by):
                if not _non_empty_str(name):
                    errors.append(f"knowledge.known_by[{idx}] 不能为空")
        if self.source_turn_id is not None and not _is_int(self.source_turn_id):
            errors.append("knowledge.source_turn_id 必须是整数或 null")
        _fail(errors)


@dataclass
class Take:
    id: int | None = None
    beat_id: int | None = None
    take_index: int | None = None
    branch_of: int | None = None
    fork_turn_idx: int | None = None
    status: str = "queued"
    voice_profile_id: int | None = None
    model: str = ""
    prompt_hash: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    cost: dict[str, Any] = field(default_factory=dict)
    judge: dict[str, Any] = field(default_factory=dict)
    created_at: str | None = None

    def validate(self, active_voice_profile_id: int | None = None) -> None:
        errors: list[str] = []
        if not _is_int(self.beat_id) or self.beat_id <= 0:
            errors.append("take.beat_id 必须是正整数")
        if not _is_int(self.take_index) or self.take_index <= 0:
            errors.append("take.take_index 必须是正整数")
        if self.status not in TAKE_STATUSES:
            errors.append(f"take.status 非法: {self.status!r}")
        if self.branch_of is not None:
            if not _is_int(self.branch_of):
                errors.append("take.branch_of 必须是整数或 null")
            if not _is_int(self.fork_turn_idx) or self.fork_turn_idx < 0:
                errors.append("take.branch_of 非空时 fork_turn_idx 必填（>=0）")
        for name in ("params", "cost", "judge"):
            if not isinstance(getattr(self, name), dict):
                errors.append(f"take.{name} 必须是对象")
        if active_voice_profile_id is not None:
            if self.voice_profile_id != active_voice_profile_id:
                errors.append("take.voice_profile_id 必须是当前 active profile")
        _fail(errors)


@dataclass
class Turn:
    id: int | None = None
    take_id: int | None = None
    idx: int = 1
    speaker_id: int | None = None
    present: list[Any] = field(default_factory=list)
    action: str = ""
    line: str = ""
    thought: str = ""
    narration: str = ""
    subtext: str = ""
    reveals: list[Any] = field(default_factory=list)
    verdict: str = ""
    created_at: str | None = None

    def validate(
        self,
        pov_character_id: int | None = None,
        silent_names: set[str] | None = None,
        speaker_name: str | None = None,
        knowledge_known_by: dict[int, set[str]] | None = None,
        line_max: int = 50,
        narration_max: int = 100,
    ) -> None:
        errors: list[str] = []
        if not _is_int(self.take_id) or self.take_id <= 0:
            errors.append("turn.take_id 必须是正整数")
        if not _is_int(self.idx) or self.idx <= 0:
            errors.append("turn.idx 必须是正整数")
        if self.speaker_id is not None and not _is_int(self.speaker_id):
            errors.append("turn.speaker_id 必须是整数或 null")
        for name in ("action", "line", "thought", "narration", "subtext", "verdict"):
            value = getattr(self, name)
            if not isinstance(value, str):
                errors.append(f"turn.{name} 必须是字符串")
        if not isinstance(self.present, list):
            errors.append("turn.present 必须是数组")
        if not isinstance(self.reveals, list):
            errors.append("turn.reveals 必须是数组")

        if isinstance(self.line, str) and len(self.line) > line_max:
            errors.append(f"turn.line 超过 {line_max} 字")
        if isinstance(self.narration, str) and len(self.narration) > narration_max:
            errors.append(f"turn.narration 超过 {narration_max} 字")
        if isinstance(self.action, str) and len(self.action) > 30:
            errors.append("turn.action 超过 30 字")
        if isinstance(self.subtext, str) and len(self.subtext) > 40:
            errors.append("turn.subtext 超过 40 字")

        if self.thought and pov_character_id is not None:
            if self.speaker_id != pov_character_id:
                errors.append("turn.thought 只允许 POV 角色")
        if silent_names and speaker_name in silent_names and self.line:
            errors.append(f"silent 角色不得有台词: {speaker_name}")

        if self.reveals and knowledge_known_by is not None:
            for idx, reveal in enumerate(self.reveals):
                kid = reveal.get("knowledge_id") if isinstance(reveal, dict) else reveal
                if not _is_int(kid) or kid not in knowledge_known_by:
                    errors.append(f"turn.reveals[{idx}] 指向未知 knowledge")
                    continue
                if speaker_name is not None and speaker_name not in knowledge_known_by[kid]:
                    errors.append(f"turn.reveals[{idx}] 说话人并不知情")
        _fail(errors)


@dataclass
class Line:
    id: int | None = None
    take_id: int | None = None
    turn_id: int | None = None
    type: str = "dialogue"
    who: str = ""
    text: str = ""
    subtext: str = ""
    used: bool = False
    created_at: str | None = None

    def validate(self) -> None:
        errors: list[str] = []
        if not _is_int(self.take_id) or self.take_id <= 0:
            errors.append("line.take_id 必须是正整数")
        if self.turn_id is not None and not _is_int(self.turn_id):
            errors.append("line.turn_id 必须是整数或 null")
        if self.type not in LINE_TYPES:
            errors.append(f"line.type 非法: {self.type!r}")
        if not isinstance(self.who, str):
            errors.append("line.who 必须是字符串")
        if not _non_empty_str(self.text):
            errors.append("line.text 不能为空")
        elif len(self.text) > 100:
            errors.append("line.text 超过 100 字")
        if not isinstance(self.subtext, str):
            errors.append("line.subtext 必须是字符串")
        if not isinstance(self.used, bool):
            errors.append("line.used 必须是布尔值")
        _fail(errors)
