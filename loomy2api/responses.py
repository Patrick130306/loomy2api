"""OpenAI Responses API <-> OpenAI Chat Completions bridge.

Codex (and other Responses API clients) send ``/v1/responses`` requests with
``input`` items, flat/namespaced tool declarations and expect ``response.*``
SSE events.  Loomy's upstream only speaks Chat Completions, so this module
translates both directions following CLIProxyAPI's Responses translator:

* request side: tool index (namespaces, custom/apply_patch, shell, client
  tool_search, ``additional_tools``), call_id normalization and ordering,
  reasoning replay/fallback, message deferral until tool outputs;
* response side: streaming ``response.*`` events with sequence numbers,
  apply_patch input delta streaming, finish_reason -> incomplete mapping,
  typed content deltas and tool identity restoration.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlsplit

from .responses_tools import (
    REASONING_UNAVAILABLE,
    TOOL_SEARCH_TYPE,
    ApplyPatchInputDecoder,
    PatchInputError,
    ShellActionError,
    ToolIndex,
    UnsupportedContentError,
    align_tool_call_messages,
    as_string,
    extract_call_id,
    incomplete_by_finish_reason,
    json_compact,
    normalize_tool_call_outputs,
    shell_call_item,
    tool_index_from_meta,
    tool_search_call_item,
    unwrap_custom_tool_input,
)

__all__ = [
    "UnsupportedContentError",
    "ResponseStreamTranslator",
    "chat_to_response",
    "responses_to_chat",
]

_MISSING = object()
_EMPTY_MEDIA_TEXT = "Attached media from tool output follows in the user message."


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


def _dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def _as_int(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(float(value.strip()))
        except (TypeError, ValueError):
            return 0
    return 0


# ------------------------------------------------------- reasoning helpers


def _collect_reasoning_texts(node: Any) -> List[str]:
    if node is None:
        return []
    if isinstance(node, list):
        out: List[str] = []
        for value in node:
            out.extend(_collect_reasoning_texts(value))
        return out
    if isinstance(node, str):
        return [node] if node else []
    if isinstance(node, dict):
        if "text" in node:
            text = as_string(node.get("text"))
            return [text] if text else []
        return []
    return []


def _collect_object_reasoning_texts(obj: Any) -> List[str]:
    if not isinstance(obj, dict):
        return []
    for key in ("reasoning_content", "reasoning", "reasoning_details"):
        texts = _collect_reasoning_texts(obj.get(key))
        if texts:
            return texts
    return []


def _collect_responses_reasoning_content(item: Dict[str, Any]) -> str:
    texts: List[str] = []
    summary = item.get("summary")
    if isinstance(summary, list):
        for entry in summary:
            if isinstance(entry, dict) and as_string(entry.get("type")) == "summary_text":
                texts.append(as_string(entry.get("text")))
    text = "".join(texts)
    return text if text else REASONING_UNAVAILABLE


def _combine_reasoning(existing: str, incoming: str) -> str:
    existing_trimmed = (existing or "").strip()
    incoming_trimmed = (incoming or "").strip()
    if not existing_trimmed:
        return incoming
    if not incoming_trimmed:
        return existing
    if existing_trimmed == REASONING_UNAVAILABLE:
        return incoming
    if (incoming_trimmed == REASONING_UNAVAILABLE
            or existing_trimmed == incoming_trimmed):
        return existing
    return existing + "\n\n" + incoming


def _is_usable_reasoning(reasoning: str) -> bool:
    trimmed = (reasoning or "").strip()
    return bool(trimmed) and trimmed != REASONING_UNAVAILABLE


def _extract_thinking_text(part: Dict[str, Any]) -> str:
    for field in ("thinking", "reasoning", "reasoning_content", "text"):
        texts = _collect_reasoning_texts(part.get(field))
        if texts:
            return "".join(texts)
    return ""


def _iter_content_segments(content: Any) -> Iterable[Tuple[bool, str]]:
    """Yield ``(is_reasoning, text)`` for string or typed content parts."""
    if content is None:
        return
    if isinstance(content, list):
        for part in content:
            if isinstance(part, str):
                yield False, part
                continue
            if not isinstance(part, dict):
                yield False, as_string(part)
                continue
            part_type = as_string(part.get("type"))
            if part_type in ("thinking", "reasoning", "thought",
                             "reasoning.text", "reasoning_text"):
                yield True, _extract_thinking_text(part)
            elif part_type in ("text", "output_text"):
                yield False, as_string(part.get("text"))
            elif part_type == "refusal":
                text = as_string(part.get("refusal"))
                if not text:
                    text = as_string(part.get("text"))
                yield False, text
            else:
                yield False, json_compact(part)
        return
    if isinstance(content, str):
        yield False, content


# ----------------------------------------------------------- media helpers


def _normalize_image_detail(value: Any) -> Tuple[str, bool]:
    if value is _MISSING:
        return "", True
    if not isinstance(value, str):
        return "", False
    normalized = value.strip().lower()
    if normalized in ("auto", "low", "high"):
        return normalized, True
    if normalized == "original":
        return "high", True
    return "", True


def _input_file_part(node: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(node, dict):
        return None
    file_id = as_string(node.get("file_id"))
    file_data = as_string(node.get("file_data"))
    if not file_id and not file_data:
        return None
    file_obj: Dict[str, Any] = {}
    if file_id:
        file_obj["file_id"] = file_id
    if file_data:
        file_obj["file_data"] = file_data
    filename = as_string(node.get("filename"))
    if filename:
        file_obj["filename"] = filename
    return {"type": "file", "file": file_obj}


def _input_audio_part(part: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    audio = part.get("input_audio")
    if not isinstance(audio, dict):
        audio = part.get("audio") if isinstance(part.get("audio"), dict) else {}
    data = as_string(audio.get("data")) or as_string(part.get("data"))
    if not data:
        return None
    audio_obj: Dict[str, Any] = {"data": data}
    fmt = as_string(audio.get("format")) or as_string(part.get("format"))
    if fmt:
        audio_obj["format"] = fmt
    return {"type": "input_audio", "input_audio": audio_obj}


def _input_video_part(part: Dict[str, Any]) -> Dict[str, Any]:
    video = part.get("video_url")
    video_obj: Dict[str, Any] = {}
    if isinstance(video, dict):
        video_obj.update(video)
    elif video is not None:
        # Keep the original JSON value so malformed URLs reach upstream
        # validation verbatim instead of being coerced to a string.
        video_obj["url"] = video
    if "processing" in part:
        video_obj["processing"] = part["processing"]
    return {"type": "video_url", "video_url": video_obj}


def _convert_message_content(item: Dict[str, Any], is_user_turn: bool) -> Any:
    content = item.get("content")
    if isinstance(content, list):
        text_parts: List[str] = []
        ordered_parts: List[Dict[str, Any]] = []
        has_media = False
        turn_sendable = 0
        dropped: List[str] = []
        for part in content:
            if isinstance(part, str):
                text_parts.append(part)
                if part:
                    turn_sendable += 1
                    ordered_parts.append({"type": "text", "text": part})
                continue
            if not isinstance(part, dict):
                continue
            content_type = as_string(part.get("type")) or "input_text"
            if content_type in ("input_text", "output_text"):
                text = as_string(part.get("text"))
                text_parts.append(text)
                if text:
                    turn_sendable += 1
                    ordered_parts.append({"type": "text", "text": text})
            elif content_type in ("input_video", "video_url"):
                ordered_parts.append(_input_video_part(part))
                has_media = True
                turn_sendable += 1
            elif content_type == "input_image":
                image_url = part.get("image_url")
                if isinstance(image_url, dict):
                    image_url = image_url.get("url")
                image_obj: Dict[str, Any] = {"url": as_string(image_url)}
                detail, ok = _normalize_image_detail(part.get("detail", _MISSING))
                if ok and detail:
                    image_obj["detail"] = detail
                ordered_parts.append({"type": "image_url", "image_url": image_obj})
                has_media = True
                turn_sendable += 1
            elif content_type == "input_file":
                file_part = _input_file_part(part)
                if file_part is not None:
                    ordered_parts.append(file_part)
                    has_media = True
                    turn_sendable += 1
                elif is_user_turn:
                    dropped.append(content_type)
            elif content_type == "input_audio":
                audio_part = _input_audio_part(part)
                if audio_part is not None:
                    ordered_parts.append(audio_part)
                    has_media = True
                    turn_sendable += 1
                elif is_user_turn:
                    dropped.append(content_type)
        if is_user_turn and dropped and turn_sendable == 0:
            raise UnsupportedContentError(dropped[0])
        if has_media:
            return ordered_parts
        return "\n".join(text_parts)
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        text = content.get("text")
        return as_string(text) if text is not None else ""
    return ""


# ----------------------------------------------------- tool output helpers


def _responses_tool_output_text(output: Any) -> str:
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        parts: List[str] = []
        for part in output:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and "text" in part:
                parts.append(as_string(part.get("text")))
        return "".join(parts)
    if isinstance(output, dict):
        return json_compact(output)
    return as_string(output)


def _chat_tool_output_image_fields(item: Dict[str, Any]) -> Tuple[str, str, bool]:
    item_type = as_string(item.get("type"))
    if item_type == "image_url":
        image = _dict(item.get("image_url"))
        url_value = image.get("url", _MISSING)
        detail_value = image.get("detail", _MISSING)
    elif item_type == "input_image":
        url_value = item.get("image_url", _MISSING)
        detail_value = item.get("detail", _MISSING)
    else:
        return "", "", False
    if not isinstance(url_value, str):
        return "", "", False
    image_url = url_value.strip()
    if not image_url:
        return "", "", False
    detail, ok = _normalize_image_detail(detail_value)
    if not ok:
        return "", "", False
    return image_url, detail, True


def _tool_output_file_part(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if as_string(item.get("type")) == "file" and isinstance(item.get("file"), dict):
        return _input_file_part(item.get("file"))
    return _input_file_part(item)


def _chat_tool_output_fallback_part(item: Any) -> Dict[str, Any]:
    if isinstance(item, str):
        text = item
    elif isinstance(item, (dict, list)):
        text = json_compact(item)
    else:
        text = as_string(item)
    return {"type": "text", "text": text}


def _chat_tool_output_content_part(item: Dict[str, Any]) -> Dict[str, Any]:
    item_type = as_string(item.get("type"))
    if item_type in ("text", "input_text", "output_text"):
        return {"type": "text", "text": as_string(item.get("text"))}
    if item_type in ("image_url", "input_image"):
        image_url, detail, ok = _chat_tool_output_image_fields(item)
        if not ok:
            return _chat_tool_output_fallback_part(item)
        image_obj: Dict[str, Any] = {"url": image_url}
        if detail:
            image_obj["detail"] = detail
        return {"type": "image_url", "image_url": image_obj}
    if item_type in ("input_file", "file"):
        file_part = _tool_output_file_part(item)
        if file_part is not None:
            return file_part
        return _chat_tool_output_fallback_part(item)
    return _chat_tool_output_fallback_part(item)


def _is_chat_tool_output_part_object(content: Any) -> bool:
    if not isinstance(content, dict):
        return False
    content_type = as_string(content.get("type")).strip().lower()
    if content_type in ("input_text", "output_text", "image_url", "input_image",
                        "input_file", "file", "input_audio", "audio",
                        "input_video", "video"):
        return True
    if content_type == "text":
        return isinstance(content.get("text"), str)
    return False


def _inspect_tool_output_parts(content: Any) -> Tuple[
        List[Any], bool, bool, bool, str, str]:
    if isinstance(content, list):
        items = content
    elif _is_chat_tool_output_part_object(content):
        items = [content]
    else:
        return [], False, False, False, "", ""
    has_image = has_file = invalid_text_or_image = False
    bad_image_type = unsupported_type = ""
    for item in items:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if not isinstance(item_type, str):
            continue
        if item_type in ("text", "input_text", "output_text"):
            if not isinstance(item.get("text"), str):
                invalid_text_or_image = True
        elif item_type in ("image_url", "input_image"):
            if not _chat_tool_output_image_fields(item)[2]:
                invalid_text_or_image = True
                if not bad_image_type:
                    bad_image_type = item_type
            else:
                has_image = True
        elif item_type in ("input_file", "file"):
            if _tool_output_file_part(item) is not None:
                has_file = True
            elif not unsupported_type:
                unsupported_type = item_type
        elif item_type in ("input_audio", "audio", "input_video", "video"):
            if not unsupported_type:
                unsupported_type = item_type
    return items, has_image, has_file, invalid_text_or_image, bad_image_type, unsupported_type


def _is_usable_stringified_image_url(raw_url: str) -> bool:
    if not raw_url or any(ch in raw_url for ch in " \t\r\n"):
        return False
    lower = raw_url.lower()
    if lower.startswith("data:"):
        rest = raw_url[5:]
        if "," not in rest:
            return False
        header, payload = rest.split(",", 1)
        if not payload.strip():
            return False
        media_type = header.strip().lower().split(";", 1)[0]
        return media_type.startswith("image/") and len(media_type) > len("image/")
    try:
        parsed = urlsplit(raw_url)
        scheme = parsed.scheme.lower()
    except ValueError:
        return False
    return scheme in ("http", "https") and bool(parsed.hostname)


def _is_strict_stringified_image_part(item: Dict[str, Any]) -> bool:
    image_url, detail, ok = _chat_tool_output_image_fields(item)
    if not ok or not _is_usable_stringified_image_url(image_url):
        return False
    item_type = as_string(item.get("type"))
    if item_type == "image_url":
        detail_exists = (isinstance(item.get("image_url"), dict)
                         and "detail" in item["image_url"])
    elif item_type == "input_image":
        detail_exists = "detail" in item
    else:
        return False
    if detail_exists and not detail:
        return False
    return True


def _parse_stringified_image_parts(raw: str) -> Optional[List[Dict[str, Any]]]:
    trimmed = raw.strip(" \t\r\n")
    if len(trimmed) < 2 or trimmed[0] != "[" or trimmed[-1] != "]":
        return None
    try:
        parsed = json.loads(raw)
    except Exception:                                 # noqa: BLE001
        return None
    if not isinstance(parsed, list) or not parsed:
        return None
    has_image = False
    for item in parsed:
        if not isinstance(item, dict):
            return None
        item_type = item.get("type")
        if not isinstance(item_type, str):
            return None
        if item_type in ("text", "input_text", "output_text"):
            if not isinstance(item.get("text"), str):
                return None
        elif item_type in ("image_url", "input_image"):
            if not _is_strict_stringified_image_part(item):
                return None
            has_image = True
        else:
            return None
    return parsed if has_image else None


def _relay_media_parts(
        items: List[Any]) -> Tuple[List[str], List[Dict[str, Any]]]:
    text_parts: List[str] = []
    media: List[Dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        item_type = as_string(item.get("type"))
        if item_type in ("input_file", "file"):
            part = _tool_output_file_part(item)
            if part is not None:
                media.append(part)
        elif item_type in ("image_url", "input_image"):
            if _chat_tool_output_image_fields(item)[2]:
                media.append(_chat_tool_output_content_part(item))
        elif item_type in ("text", "input_text", "output_text"):
            if isinstance(item.get("text"), str):
                text_parts.append(item["text"])
            else:
                text_parts.append(_chat_tool_output_fallback_part(item)["text"])
        else:
            text_parts.append(_chat_tool_output_fallback_part(item)["text"])
    return text_parts, media


def _set_tool_output_content(output: Any, custom: bool) -> Tuple[str, List[Dict[str, Any]]]:
    """Return ``(tool_message_content, media_parts_for_user_turn)``.

    Loomy's upstreams only accept text in Chat Completions tool messages, so
    every media part is relayed in a following user turn (CLIProxyAPI's
    ``relayToolFiles`` behaviour, extended to inline images).
    """
    if isinstance(output, str):
        parts = _parse_stringified_image_parts(output)
        if parts is not None:
            text_parts, media = _relay_media_parts(parts)
            return ("\n".join(text_parts) if text_parts else _EMPTY_MEDIA_TEXT), media
        return output, []

    items, has_image, has_file, invalid, bad_image_type, unsupported = (
        _inspect_tool_output_parts(output))
    if unsupported:
        raise UnsupportedContentError(unsupported)
    if custom:
        if not (has_file
                or (isinstance(output, dict) and (has_image or bad_image_type))
                or (has_image and not invalid)):
            return _responses_tool_output_text(output), []

    if has_file or (isinstance(output, dict) and has_image):
        if bad_image_type:
            raise UnsupportedContentError(bad_image_type)
        text_parts, media = _relay_media_parts(items)
        content = "\n".join(text_parts) if text_parts else _EMPTY_MEDIA_TEXT
        return content, media
    if isinstance(output, dict) and bad_image_type:
        raise UnsupportedContentError(bad_image_type)
    if has_image and not invalid:
        text_parts, media = _relay_media_parts(items)
        content = "\n".join(text_parts) if text_parts else _EMPTY_MEDIA_TEXT
        return content, media

    if isinstance(output, dict):
        return json_compact(output), []
    if isinstance(output, list):
        return json_compact(output), []
    return as_string(output), []


def _append_standalone_output(messages: List[Dict[str, Any]], output: Any,
                              custom: bool) -> None:
    if output is None:
        return
    content, media = _set_tool_output_content(output, custom)
    if media:
        parts: List[Dict[str, Any]] = []
        if content and content != _EMPTY_MEDIA_TEXT:
            parts.append({"type": "text", "text": content})
        parts.extend(media)
        if parts:
            messages.append({"role": "user", "content": parts})
        return
    if not content.strip():
        return
    messages.append({"role": "user", "content": content})


def _append_paired_output(messages: List[Dict[str, Any]], call_id: str,
                          output: Any, custom: bool,
                          pending_media: List[Dict[str, Any]]) -> None:
    if output is None:
        messages.append({"role": "tool", "tool_call_id": call_id, "content": ""})
        return
    content, media = _set_tool_output_content(output, custom)
    messages.append({"role": "tool", "tool_call_id": call_id, "content": content})
    if media:
        pending_media.extend(media)


# ------------------------------------------------------- request conversion


def _has_reasoning_in_session(req: Dict[str, Any], items: List[Any]) -> bool:
    found = False
    reasoning = req.get("reasoning")
    if isinstance(reasoning, dict) and "effort" in reasoning:
        effort = as_string(reasoning.get("effort")).strip().lower()
        found = effort not in ("", "none", "0", "false")
    elif "reasoning_effort" in req:
        effort = as_string(req.get("reasoning_effort")).strip().lower()
        found = effort not in ("", "none", "0", "false")
    elif "reasoning" in req:
        raw = as_string(reasoning).strip().lower()
        found = raw not in ("", "none", "false", "{}")
    if not found:
        for item in items:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "reasoning" or "reasoning_content" in item:
                found = True
                break
    return found


def _convert_tool_choice(choice: Any, index: ToolIndex) -> Any:
    if not isinstance(choice, dict):
        return choice
    choice_type = as_string(choice.get("type"))
    if choice_type == "shell":
        name = index.shell_name()
        if name:
            return {"type": "function", "function": {"name": name}}
    if choice_type == TOOL_SEARCH_TYPE:
        name = index.tool_search_name()
        if name:
            return {"type": "function", "function": {"name": name}}
    if choice_type not in ("function", "custom"):
        if choice_type == "allowed_tools":
            # Chat Completions has no allowed_tools mode; fall back to auto.
            return "auto"
        return choice
    fn = _dict(choice.get("function"))
    custom = _dict(choice.get("custom"))
    name = ""
    if fn.get("name"):
        name = as_string(fn.get("name"))
    elif custom.get("name"):
        name = as_string(custom.get("name"))
    elif choice.get("name"):
        name = as_string(choice.get("name"))
    if not name:
        return choice
    namespace = (
        as_string(choice.get("namespace")).strip()
        or as_string(fn.get("namespace")).strip()
        or as_string(custom.get("namespace")).strip()
    )
    mapped = (index.namespace_name(namespace, name) if namespace
              else index.canonical_name(name))
    return {"type": "function", "function": {"name": mapped}}


class _RequestBuilder:
    def __init__(self, tool_index: ToolIndex, has_reasoning: bool):
        self.tool_index = tool_index
        self.has_reasoning = has_reasoning
        self.messages: List[Dict[str, Any]] = []
        self.pending_tool_calls: List[Dict[str, Any]] = []
        self.pending_tool_call_ids: List[str] = []
        self.pending_reasoning = ""
        self.latest_reasoning = ""
        self.awaiting: set = set()
        self.output_counts: Dict[str, int] = {}
        self.duplicate_output_ids: set = set()
        self.mergeable_index = -1
        self.pending_media: List[Dict[str, Any]] = []

    def _fallback_tool_reasoning(self) -> str:
        if self.latest_reasoning:
            return self.latest_reasoning
        if self.has_reasoning:
            return REASONING_UNAVAILABLE
        return ""

    def _take_pending_reasoning(self) -> str:
        text = self.pending_reasoning
        self.pending_reasoning = ""
        return text

    def flush_pending_tool_calls(self) -> None:
        if not self.pending_tool_calls:
            return
        reasoning = self._take_pending_reasoning()
        merged = False
        idx = self.mergeable_index
        if idx >= 0 and idx == len(self.messages) - 1:
            message = self.messages[idx]
            if message.get("role") == "assistant" and "tool_calls" not in message:
                message["tool_calls"] = list(self.pending_tool_calls)
                combined = _combine_reasoning(
                    as_string(message.get("reasoning_content")), reasoning)
                if combined:
                    message["reasoning_content"] = combined
                    if _is_usable_reasoning(combined):
                        self.latest_reasoning = combined
                else:
                    fallback = self._fallback_tool_reasoning()
                    if fallback:
                        message["reasoning_content"] = fallback
                merged = True
        if not merged:
            message = {"role": "assistant",
                       "tool_calls": list(self.pending_tool_calls)}
            if reasoning:
                message["reasoning_content"] = reasoning
                if _is_usable_reasoning(reasoning):
                    self.latest_reasoning = reasoning
            else:
                fallback = self._fallback_tool_reasoning()
                if fallback:
                    message["reasoning_content"] = fallback
            self.messages.append(message)
        for call_id in self.pending_tool_call_ids:
            trimmed = call_id.strip()
            if trimmed:
                self.awaiting.add(trimmed)
        self.pending_tool_calls = []
        self.pending_tool_call_ids = []
        self.mergeable_index = -1

    def flush_pending_media(self) -> None:
        if not self.pending_media:
            return
        parts: List[Dict[str, Any]] = [{"type": "text", "text": "[image]"}]
        parts.extend(self.pending_media)
        self.messages.append({"role": "user", "content": parts})
        self.pending_media = []

    def append_pending_reasoning_message(self) -> None:
        reasoning = self._take_pending_reasoning()
        if not reasoning:
            return
        if _is_usable_reasoning(reasoning):
            self.latest_reasoning = reasoning
        self.messages.append({"role": "assistant", "content": "",
                              "reasoning_content": reasoning})

    def handle_message(self, item: Dict[str, Any]) -> None:
        role = as_string(item.get("role")) or "user"
        is_user = role == "user"
        self.mergeable_index = -1
        if role != "assistant":
            self.append_pending_reasoning_message()
            self.latest_reasoning = ""
        content = _convert_message_content(item, is_user)
        message: Dict[str, Any] = {"role": role, "content": content}
        if role == "assistant":
            reasoning = _combine_reasoning(
                self._take_pending_reasoning(),
                as_string(item.get("reasoning_content")))
            if reasoning:
                message["reasoning_content"] = reasoning
                if _is_usable_reasoning(reasoning):
                    self.latest_reasoning = reasoning
        self.messages.append(message)
        if role == "assistant":
            self.mergeable_index = len(self.messages) - 1

    def handle_function_call(self, item: Dict[str, Any]) -> None:
        reasoning = as_string(item.get("reasoning_content"))
        self.pending_reasoning = _combine_reasoning(
            self.pending_reasoning, reasoning)
        if _is_usable_reasoning(reasoning):
            self.latest_reasoning = reasoning
        call_id = extract_call_id(item)
        tool_call: Dict[str, Any] = {
            "id": call_id,
            "type": "function",
            "function": {"name": "", "arguments": "{}"},
        }
        if "name" in item:
            name = as_string(item.get("name"))
            namespace = as_string(item.get("namespace")).strip()
            function_name = (self.tool_index.namespace_name(namespace, name)
                             if namespace
                             else self.tool_index.canonical_name(name))
            tool_call["function"]["name"] = function_name
        arguments = item.get("arguments")
        if "arguments" in item and as_string(arguments).strip() != "":
            tool_call["function"]["arguments"] = as_string(arguments)
        self.pending_tool_calls.append(tool_call)
        if call_id:
            self.pending_tool_call_ids.append(call_id)

    def handle_custom_tool_call(self, item: Dict[str, Any]) -> None:
        reasoning = as_string(item.get("reasoning_content"))
        self.pending_reasoning = _combine_reasoning(
            self.pending_reasoning, reasoning)
        if _is_usable_reasoning(reasoning):
            self.latest_reasoning = reasoning
        call_id = extract_call_id(item)
        name = as_string(item.get("name"))
        namespace = as_string(item.get("namespace"))
        function_name = (self.tool_index.namespace_name(namespace, name)
                         if namespace
                         else self.tool_index.canonical_name(name))
        raw_input = as_string(item.get("input"))
        arguments = json_compact({"input": raw_input})
        self.pending_tool_calls.append({
            "id": call_id,
            "type": "function",
            "function": {"name": function_name, "arguments": arguments},
        })
        if call_id:
            self.pending_tool_call_ids.append(call_id)

    def handle_output(self, item: Dict[str, Any], custom: bool) -> None:
        self.mergeable_index = -1
        call_id = extract_call_id(item)
        if call_id:
            self.output_counts[call_id] = self.output_counts.get(call_id, 0) + 1
            if self.output_counts[call_id] > 1:
                self.duplicate_output_ids.add(call_id)
        output = item.get("output")
        if call_id not in self.awaiting:
            _append_standalone_output(self.messages, output, custom)
            return
        self.awaiting.discard(call_id)
        _append_paired_output(self.messages, call_id, output, custom,
                              self.pending_media)
        if not self.awaiting:
            self.flush_pending_media()

    def handle_agent_message(self, item: Dict[str, Any]) -> None:
        self.mergeable_index = -1
        content = item.get("content")
        texts: List[str] = []
        if isinstance(content, str):
            texts = [content]
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    texts.append(part)
                elif isinstance(part, dict) and part.get("text") is not None:
                    texts.append(as_string(part.get("text")))
        text = "\n".join(t for t in texts if t).strip()
        if text:
            self.messages.append({"role": "user", "content": text})


def responses_to_chat(req: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Translate a ``/v1/responses`` request into Chat Completions."""
    if not isinstance(req, dict):
        req = {}
    tool_index = ToolIndex(req)
    builder: Optional[_RequestBuilder] = None
    duplicate_output_ids: set = set()
    raw_input = req.get("input")
    has_reasoning = _has_reasoning_in_session(
        req, raw_input if isinstance(raw_input, list) else [])
    messages: List[Dict[str, Any]] = []

    # Instructions become a leading system message; developer/system messages
    # inside ``input`` keep their role and position (Loomy accepts both).
    instructions = req.get("instructions")
    if instructions is not None:
        text = as_string(instructions)
        if text.strip():
            messages.append({"role": "system", "content": text})

    if isinstance(raw_input, list):
        items = tool_index.tool_search_history(
            tool_index.shell_history(raw_input))
        explicit_counts: Dict[str, int] = {}
        missing_id_outputs = 0
        for item in items:
            if not isinstance(item, dict):
                continue
            if item.get("type") in ("function_call_output",
                                    "custom_tool_call_output"):
                cid = extract_call_id(item)
                if cid:
                    explicit_counts[cid] = explicit_counts.get(cid, 0) + 1
                else:
                    missing_id_outputs += 1
        unclaimed: set = set()
        for item in items:
            if not isinstance(item, dict):
                continue
            if item.get("type") in ("function_call", "custom_tool_call"):
                cid = extract_call_id(item)
                if cid and explicit_counts.get(cid, 0) == 0:
                    unclaimed.add(cid)
        normalized = normalize_tool_call_outputs(items)
        if (missing_id_outputs > 1
                or (missing_id_outputs > 0 and len(unclaimed) > 1)):
            for idx, item in enumerate(normalized):
                if not isinstance(item, dict):
                    continue
                if item.get("type") not in ("function_call_output",
                                            "custom_tool_call_output"):
                    continue
                if idx < len(items) and extract_call_id(items[idx]) == "":
                    cleaned = dict(item)
                    cleaned.pop("call_id", None)
                    cleaned.pop("tool_call_id", None)
                    cleaned.pop("callId", None)
                    normalized[idx] = cleaned

        has_reasoning = _has_reasoning_in_session(req, items)
        builder = _RequestBuilder(tool_index, has_reasoning)
        builder.messages = messages
        for item in normalized:
            if not isinstance(item, dict):
                continue
            item_type = as_string(item.get("type"))
            if item_type == "" and as_string(item.get("role")) != "":
                item_type = "message"
            if item_type not in ("function_call", "custom_tool_call"):
                builder.flush_pending_tool_calls()
            if item_type not in ("function_call_output",
                                 "custom_tool_call_output"):
                builder.flush_pending_media()
            if item_type in ("message", ""):
                builder.handle_message(item)
            elif item_type == "reasoning":
                reasoning = _collect_responses_reasoning_content(item)
                builder.pending_reasoning = _combine_reasoning(
                    builder.pending_reasoning, reasoning)
                if _is_usable_reasoning(reasoning):
                    builder.latest_reasoning = reasoning
            elif item_type == "function_call":
                builder.handle_function_call(item)
            elif item_type == "custom_tool_call":
                builder.handle_custom_tool_call(item)
            elif item_type == "function_call_output":
                builder.handle_output(item, False)
            elif item_type == "custom_tool_call_output":
                builder.handle_output(item, True)
            elif item_type == "agent_message":
                builder.handle_agent_message(item)
            else:
                builder.mergeable_index = -1
        builder.flush_pending_tool_calls()
        builder.flush_pending_media()
        builder.append_pending_reasoning_message()
        messages = builder.messages
        duplicate_output_ids = builder.duplicate_output_ids
    elif isinstance(raw_input, str):
        messages.append({"role": "user", "content": raw_input})

    if messages:
        messages = align_tool_call_messages(messages, duplicate_output_ids)
    else:
        messages = [{"role": "user", "content": ""}]

    payload: Dict[str, Any] = {
        "model": req.get("model"),
        "messages": messages,
        "stream": bool(req.get("stream")),
    }
    if "max_output_tokens" in req:
        payload["max_tokens"] = req["max_output_tokens"]
    for src in ("temperature", "top_p"):
        if req.get(src) is not None:
            payload[src] = req[src]
    if isinstance(req.get("metadata"), dict):
        payload["metadata"] = req["metadata"]
    if req.get("user"):
        payload["user"] = req["user"]

    text_cfg = req.get("text")
    if isinstance(text_cfg, dict):
        fmt = _dict(text_cfg.get("format"))
        format_type = as_string(fmt.get("type"))
        if format_type in ("text", "json_object"):
            payload["response_format"] = {"type": format_type}
        elif format_type == "json_schema":
            json_schema: Dict[str, Any] = {}
            for field in ("name", "description", "strict"):
                if field in fmt:
                    json_schema[field] = fmt[field]
            if "schema" in fmt:
                json_schema["schema"] = fmt["schema"]
            payload["response_format"] = {
                "type": "json_schema", "json_schema": json_schema}

    chat_tools = tool_index.chat_tools()
    if chat_tools:
        payload["tools"] = chat_tools
        if "parallel_tool_calls" in req:
            payload["parallel_tool_calls"] = bool(req["parallel_tool_calls"])
        if req.get("tool_choice") is not None:
            payload["tool_choice"] = _convert_tool_choice(
                req.get("tool_choice"), tool_index)

    reasoning_cfg = req.get("reasoning")
    if isinstance(reasoning_cfg, dict) and "effort" in reasoning_cfg:
        effort = as_string(reasoning_cfg.get("effort")).strip().lower()
        if effort:
            payload["reasoning_effort"] = effort

    tool_map = {
        chat_name: {
            "name": decl.local_name,
            "namespace": decl.namespace or None,
            "custom": decl.custom,
        }
        for chat_name, decl in tool_index.by_chat.items()
    }
    meta = {
        "response_id": _new_id("resp"),
        "custom_names": set(tool_index.custom),
        "tool_map": tool_map,
        "tool_index": tool_index,
        "has_reasoning": has_reasoning,
        "request_has_reasoning": "reasoning" in req,
    }
    if isinstance(req.get("parallel_tool_calls"), bool):
        meta["parallel_tool_calls"] = req["parallel_tool_calls"]
    return payload, meta


# ------------------------------------------------------ response conversion


def _usage_dict(usage: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    usage = usage if isinstance(usage, dict) else {}
    prompt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    completion = int(usage.get("completion_tokens")
                     or usage.get("output_tokens") or 0)
    total = int(usage.get("total_tokens") or (prompt + completion))
    prompt_details = usage.get("prompt_tokens_details")
    if not isinstance(prompt_details, dict):
        prompt_details = {}
    completion_details = usage.get("completion_tokens_details")
    if not isinstance(completion_details, dict):
        completion_details = {}
    output_details = usage.get("output_tokens_details")
    if not isinstance(output_details, dict):
        output_details = {}
    reasoning = output_details.get("reasoning_tokens")
    if reasoning is None:
        reasoning = completion_details.get("reasoning_tokens")
    return {
        "input_tokens": prompt,
        "input_tokens_details": {
            "cached_tokens": int(prompt_details.get("cached_tokens") or 0),
        },
        "output_tokens": completion,
        "output_tokens_details": {
            "reasoning_tokens": int(reasoning or 0),
        },
        "total_tokens": total,
    }


def _response_object(response_id: str, model: str, output: List[Dict[str, Any]],
                     usage: Optional[Dict[str, Any]] = None,
                     status: str = "completed",
                     end_turn: Optional[bool] = None,
                     error: Optional[Dict[str, Any]] = None,
                     incomplete_details: Optional[Dict[str, Any]] = None,
                     created_at: Optional[int] = None,
                     background: bool = False) -> Dict[str, Any]:
    obj: Dict[str, Any] = {
        "id": response_id,
        "object": "response",
        "created_at": created_at if created_at is not None else int(time.time()),
        "status": status,
        "background": background,
        "model": model,
        "output": output,
        "parallel_tool_calls": True,
        "error": error,
        "incomplete_details": incomplete_details,
    }
    if usage is not None:
        obj["usage"] = _usage_dict(usage)
    if end_turn is not None:
        obj["end_turn"] = end_turn
    return obj


def _tool_input_failure_response(response_id: str, message: str) -> Dict[str, Any]:
    return {
        "id": response_id,
        "object": "response",
        "status": "failed",
        "error": {
            "type": "server_error",
            "code": "invalid_tool_arguments",
            "message": message,
            "param": None,
        },
    }


def chat_to_response(obj: Dict[str, Any], model: str,
                     meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Translate a non-streaming Chat Completion into a Response object."""
    if not isinstance(obj, dict):
        obj = {}
    meta = meta if isinstance(meta, dict) else {}
    tool_index = tool_index_from_meta(meta)
    has_reasoning = bool(meta.get(
        "request_has_reasoning", meta.get("has_reasoning")))
    choices = obj.get("choices")
    if not isinstance(choices, list):
        choices = []
    first_choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    finish_reason = as_string(first_choice.get("finish_reason"))
    incomplete_details = incomplete_by_finish_reason(finish_reason)
    is_incomplete = incomplete_details is not None
    status = "incomplete" if is_incomplete else "completed"

    response_id = str(meta.get("response_id") or "")
    if not response_id:
        response_id = as_string(obj.get("id")) or _new_id("resp")
    created_at = _as_int(obj.get("created")) or int(time.time())
    rid = response_id[5:] if response_id.startswith("resp_") else response_id

    parsed_contents: List[Tuple[str, str]] = []
    for choice in choices:
        message = _dict(choice.get("message")) if isinstance(choice, dict) else {}
        reasoning_parts: List[str] = []
        text_parts: List[str] = []
        for is_reasoning, text in _iter_content_segments(message.get("content")):
            if not text:
                continue
            if is_reasoning:
                reasoning_parts.append(text)
            else:
                text_parts.append(text)
        parsed_contents.append(("".join(reasoning_parts), "".join(text_parts)))

    first_message = _dict(first_choice.get("message"))
    rc_text = "".join(_collect_object_reasoning_texts(first_message))
    if not rc_text and parsed_contents:
        rc_text = parsed_contents[0][0]
    include_reasoning = bool(rc_text) or has_reasoning
    output: List[Dict[str, Any]] = []
    if include_reasoning:
        reasoning_item: Dict[str, Any] = {
            "id": f"rs_{rid}",
            "type": "reasoning",
            "encrypted_content": "",
            "summary": [],
        }
        if rc_text:
            reasoning_item["summary"] = [{"type": "summary_text", "text": rc_text}]
        output.append(reasoning_item)

    for i, choice in enumerate(choices):
        if not isinstance(choice, dict):
            continue
        message = _dict(choice.get("message"))
        choice_idx = _as_int(choice.get("index"))
        if i > 0:
            extra_rc = "".join(_collect_object_reasoning_texts(message))
            if not extra_rc and i < len(parsed_contents):
                extra_rc = parsed_contents[i][0]
            if extra_rc:
                output.append({
                    "id": f"rs_{rid}_{choice_idx}",
                    "type": "reasoning",
                    "encrypted_content": "",
                    "summary": [{"type": "summary_text", "text": extra_rc}],
                })
        text_content = parsed_contents[i][1] if i < len(parsed_contents) else ""
        if text_content:
            item_status = "incomplete" if is_incomplete else "completed"
            output.append({
                "id": f"msg_{response_id}_{choice_idx}",
                "type": "message",
                "status": item_status,
                "content": [{
                    "type": "output_text",
                    "annotations": [],
                    "logprobs": [],
                    "text": text_content,
                }],
                "role": "assistant",
            })
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            for tc_index, tc in enumerate(tool_calls):
                if not isinstance(tc, dict):
                    continue
                call_id = as_string(tc.get("id"))
                if not call_id:
                    call_id = f"call_{response_id}_{choice_idx}_{tc_index}"
                fn = _dict(tc.get("function"))
                name = tool_index.canonical_name(as_string(fn.get("name")))
                arguments = as_string(fn.get("arguments"))
                tool_status = "incomplete" if is_incomplete else "completed"
                if tool_index.is_shell(name):
                    try:
                        output.append(shell_call_item(
                            call_id, arguments, tool_status))
                    except ShellActionError as exc:
                        return _tool_input_failure_response(response_id, str(exc))
                    continue
                if tool_index.is_tool_search(name):
                    output.append(tool_search_call_item(
                        call_id, arguments, tool_status))
                    continue
                if name in tool_index.custom:
                    input_text = ""
                    if tool_index.is_apply_patch(name):
                        decoder = ApplyPatchInputDecoder()
                        try:
                            _tail, input_text = decoder.finish(arguments)
                        except PatchInputError:
                            return _tool_input_failure_response(
                                response_id,
                                "Invalid apply_patch tool arguments received "
                                "from upstream.")
                    else:
                        input_text = unwrap_custom_tool_input(arguments)
                    item: Dict[str, Any] = {
                        "id": f"ctc_{call_id}",
                        "type": "custom_tool_call",
                        "status": tool_status,
                        "input": input_text,
                        "call_id": call_id,
                    }
                    tool_index.apply_identity(item, name)
                    output.append(item)
                    continue
                item = {
                    "id": f"fc_{call_id}",
                    "type": "function_call",
                    "status": tool_status,
                    "arguments": arguments,
                    "call_id": call_id,
                }
                tool_index.apply_identity(item, name)
                output.append(item)

    has_tool = False
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        calls = _dict(choice.get("message")).get("tool_calls")
        if isinstance(calls, list) and calls:
            has_tool = True
            break
    usage = obj.get("usage")
    response = _response_object(
        response_id,
        str(obj.get("model") or model),
        output,
        usage=(usage if isinstance(usage, dict)
               and any(k in usage for k in (
                   "prompt_tokens", "completion_tokens", "total_tokens"))
               else None),
        status=status,
        end_turn=(finish_reason != "tool_calls" and not has_tool),
        incomplete_details=incomplete_details,
        created_at=created_at,
    )
    if isinstance(usage, dict) and "usage" not in response:
        response["usage"] = usage
    if isinstance(meta.get("parallel_tool_calls"), bool):
        response["parallel_tool_calls"] = meta["parallel_tool_calls"]
    return response


# ------------------------------------------------------ streaming translator


class ResponseStreamTranslator:
    """Translate Chat Completions SSE chunks into Responses API SSE events.

    Usage::

        tr = ResponseStreamTranslator(model, meta)
        for event, data in tr.start(): ...
        for chunk in openai_chunks:
            for event, data in tr.feed(chunk): ...
        for event, data in tr.finish(): ...
    """

    def __init__(self, model: str, meta: Optional[Dict[str, Any]] = None):
        self.model = model
        self.meta = meta if isinstance(meta, dict) else {}
        self._index = tool_index_from_meta(self.meta)
        self._has_reasoning = bool(self.meta.get("has_reasoning"))
        self.response_id = str(self.meta.get("response_id") or "")
        self.created_at = int(time.time())
        self.usage: Dict[str, Any] = {}
        self.served_model = ""
        self.finish_reason: Optional[str] = None

        self._seq = 0
        self._started = False
        self._terminal = False
        self._terminal_failed = False
        self.failure_message = ""
        self._tool_input_error: Optional[str] = None
        self._finish_reason = ""
        self._usage_seen = False

        self._next_output_ix = 0
        self._output_items: Dict[int, Dict[str, Any]] = {}
        self._reasoning_id = ""
        self._reasoning_index = -1
        self._reasoning_parts: List[str] = []
        self._reasonings_done: List[Dict[str, Any]] = []

        self._msg_output_ix: Dict[int, int] = {}
        self._msg_current_id: Dict[int, str] = {}
        self._msg_seg_count: Dict[int, int] = {}
        self._msg_item_added: Dict[int, bool] = {}
        self._msg_content_added: Dict[int, bool] = {}
        self._msg_text_buf: Dict[int, List[str]] = {}

        self._tool_states: Dict[str, Dict[str, Any]] = {}

    @property
    def failed_terminal(self) -> bool:
        return self._terminal_failed

    # -- event helpers ---------------------------------------------------

    def _ev(self, event: str, **fields: Any) -> Tuple[str, Dict[str, Any]]:
        self._seq += 1
        data: Dict[str, Any] = {"type": event, "sequence_number": self._seq}
        data.update(fields)
        return event, data

    def _ensure_response_id(self, upstream_id: str = "") -> str:
        if not self.response_id:
            self.response_id = str(upstream_id or "") or _new_id("resp")
        return self.response_id

    def _alloc_output_index(self) -> int:
        index = self._next_output_ix
        self._next_output_ix += 1
        return index

    def _apply_identity(self, item: Dict[str, Any], qualified_name: str) -> None:
        self._index.apply_identity(item, qualified_name)

    # -- lifecycle -------------------------------------------------------

    def start(self) -> List[Tuple[str, Dict[str, Any]]]:
        if self._started:
            return []
        return self._start_events()

    def _start_events(self) -> List[Tuple[str, Dict[str, Any]]]:
        self._started = True
        response_id = self._ensure_response_id()
        created: Dict[str, Any] = {
            "id": response_id,
            "object": "response",
            "created_at": self.created_at,
            "status": "in_progress",
            "background": False,
            "error": None,
            "output": [],
        }
        if self.model:
            created["model"] = self.model
        in_progress: Dict[str, Any] = {
            "id": response_id,
            "object": "response",
            "created_at": self.created_at,
            "status": "in_progress",
            "output": [],
        }
        if self.model:
            in_progress["model"] = self.model
        return [
            self._ev("response.created", response=created),
            self._ev("response.in_progress", response=in_progress),
        ]

    def _init_response(self, obj: Dict[str, Any]) -> None:
        if not self.response_id:
            self.response_id = as_string(obj.get("id")) or _new_id("resp")
        created = obj.get("created")
        if (isinstance(created, (int, float))
                and not isinstance(created, bool) and int(created) > 0):
            self.created_at = int(created)

    # -- reasoning / message items --------------------------------------

    def _stop_reasoning(self) -> List[Tuple[str, Dict[str, Any]]]:
        if not self._reasoning_id:
            return []
        text = "".join(self._reasoning_parts)
        reasoning_id = self._reasoning_id
        index = self._reasoning_index
        events = [
            self._ev("response.reasoning_summary_text.done",
                     item_id=reasoning_id, output_index=index,
                     summary_index=0, text=text),
            self._ev("response.reasoning_summary_part.done",
                     item_id=reasoning_id, output_index=index,
                     summary_index=0,
                     part={"type": "summary_text", "text": text}),
            self._ev("response.output_item.done",
                     item={"id": reasoning_id, "type": "reasoning",
                           "encrypted_content": "",
                           "summary": [{"type": "summary_text", "text": text}]},
                     output_index=index),
        ]
        self._output_items[index] = {
            "id": reasoning_id,
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": text}],
        }
        self._reasonings_done.append(
            {"id": reasoning_id, "output_index": index})
        self._reasoning_id = ""
        self._reasoning_index = -1
        self._reasoning_parts = []
        return events

    def _emit_reasoning_delta(self, choice_idx: int, text: str) -> List[Tuple[str, Dict[str, Any]]]:
        if not text:
            return []
        events = self._emit_message_item_done(choice_idx)
        if not self._reasoning_id:
            response_id = self._ensure_response_id()
            if not self._reasonings_done:
                self._reasoning_id = f"rs_{response_id}_{choice_idx}"
            else:
                self._reasoning_id = (
                    f"rs_{response_id}_{choice_idx}_{len(self._reasonings_done)}")
            self._reasoning_index = self._alloc_output_index()
            self._reasoning_parts = []
            events.append(self._ev(
                "response.output_item.added",
                output_index=self._reasoning_index,
                item={"id": self._reasoning_id, "type": "reasoning",
                      "status": "in_progress", "summary": []}))
            events.append(self._ev(
                "response.reasoning_summary_part.added",
                item_id=self._reasoning_id,
                output_index=self._reasoning_index,
                summary_index=0,
                part={"type": "summary_text", "text": ""}))
        self._reasoning_parts.append(text)
        events.append(self._ev(
            "response.reasoning_summary_text.delta",
            item_id=self._reasoning_id,
            output_index=self._reasoning_index,
            summary_index=0, delta=text))
        return events

    def _emit_text_delta(self, choice_idx: int, text: str) -> List[Tuple[str, Dict[str, Any]]]:
        if not text:
            return []
        events: List[Tuple[str, Dict[str, Any]]] = []
        if self._reasoning_id:
            events.extend(self._stop_reasoning())
        response_id = self._ensure_response_id()
        if choice_idx not in self._msg_output_ix:
            self._msg_output_ix[choice_idx] = self._alloc_output_index()
            segment = self._msg_seg_count.get(choice_idx, 0)
            self._msg_seg_count[choice_idx] = segment + 1
            if segment == 0:
                self._msg_current_id[choice_idx] = f"msg_{response_id}_{choice_idx}"
            else:
                self._msg_current_id[choice_idx] = (
                    f"msg_{response_id}_{choice_idx}_{segment}")
        msg_id = self._msg_current_id[choice_idx]
        msg_index = self._msg_output_ix[choice_idx]
        if not self._msg_item_added.get(choice_idx):
            events.append(self._ev(
                "response.output_item.added",
                output_index=msg_index,
                item={"id": msg_id, "type": "message",
                      "status": "in_progress", "content": [],
                      "role": "assistant"}))
            self._msg_item_added[choice_idx] = True
        if not self._msg_content_added.get(choice_idx):
            events.append(self._ev(
                "response.content_part.added",
                item_id=msg_id, output_index=msg_index, content_index=0,
                part={"type": "output_text", "annotations": [],
                      "logprobs": [], "text": ""}))
            self._msg_content_added[choice_idx] = True
        events.append(self._ev(
            "response.output_text.delta",
            item_id=msg_id, output_index=msg_index, content_index=0,
            delta=text, logprobs=[]))
        self._msg_text_buf.setdefault(choice_idx, []).append(text)
        return events

    def _emit_message_item_done(self, choice_idx: int) -> List[Tuple[str, Dict[str, Any]]]:
        if not self._msg_item_added.get(choice_idx):
            return []
        response_id = self._ensure_response_id()
        msg_id = (self._msg_current_id.get(choice_idx)
                  or f"msg_{response_id}_{choice_idx}")
        msg_index = self._msg_output_ix.get(choice_idx, 0)
        full_text = "".join(self._msg_text_buf.get(choice_idx, []))
        events = [
            self._ev("response.output_text.done",
                     item_id=msg_id, output_index=msg_index, content_index=0,
                     text=full_text, logprobs=[]),
            self._ev("response.content_part.done",
                     item_id=msg_id, output_index=msg_index, content_index=0,
                     part={"type": "output_text", "annotations": [],
                           "logprobs": [], "text": full_text}),
        ]
        msg_status = ("incomplete" if incomplete_by_finish_reason(self._finish_reason)
                      else "completed")
        item = {
            "id": msg_id,
            "type": "message",
            "status": msg_status,
            "content": [{
                "type": "output_text",
                "annotations": [],
                "logprobs": [],
                "text": full_text,
            }],
            "role": "assistant",
        }
        events.append(self._ev("response.output_item.done",
                               output_index=msg_index, item=item))
        self._output_items[msg_index] = item
        self._msg_item_added.pop(choice_idx, None)
        self._msg_content_added.pop(choice_idx, None)
        self._msg_output_ix.pop(choice_idx, None)
        self._msg_text_buf.pop(choice_idx, None)
        self._msg_current_id.pop(choice_idx, None)
        return events

    # -- tool items ------------------------------------------------------

    def _fail_tool_input(self, message: str,
                         generic_apply_patch: bool = False) -> List[Tuple[str, Dict[str, Any]]]:
        if self._tool_input_error:
            return []
        self._tool_input_error = message
        self._terminal = True
        self._terminal_failed = True
        self.failure_message = message
        display = ("Invalid apply_patch tool arguments received from upstream."
                   if generic_apply_patch else message)
        response = _tool_input_failure_response(
            self._ensure_response_id(), display)
        return [self._ev("response.failed", response=response)]

    def _emit_tool_item(self, key: str, force: bool) -> List[Tuple[str, Dict[str, Any]]]:
        state = self._tool_states.get(key)
        if state is None or state["item_added"]:
            return []
        call_id = state["call_id"]
        name = self._index.canonical_name(state["name"])
        state["name"] = name
        if not force and (call_id == "" or name == ""):
            return []
        if name == "":
            custom_name, ok = self._index.single_custom_name()
            if ok and custom_name:
                name = custom_name
                state["name"] = custom_name
        if self._index.is_apply_patch(name) and state["identity_conflict"]:
            return self._fail_tool_input(
                "conflicting apply_patch call identity", generic_apply_patch=True)
        if call_id == "":
            call_id = (f"call_{self._ensure_response_id()}_"
                       f"{key.replace(':', '_')}")
            state["call_id"] = call_id
        output_index = state["output_index"]
        is_custom = name in self._index.custom
        state["custom"] = is_custom
        events: List[Tuple[str, Dict[str, Any]]] = []
        if self._index.is_shell(name):
            item: Dict[str, Any] = {
                "id": f"sh_{call_id}",
                "type": "shell_call",
                "status": "in_progress",
                "call_id": call_id,
                "action": {"commands": []},
            }
            events.append(self._ev("response.output_item.added",
                                   output_index=output_index, item=item))
        elif self._index.is_tool_search(name):
            item = {
                "id": f"tsc_{call_id}",
                "type": "tool_search_call",
                "status": "in_progress",
                "execution": "client",
                "call_id": call_id,
                "arguments": {},
            }
            events.append(self._ev("response.output_item.added",
                                   output_index=output_index, item=item))
        elif is_custom:
            if self._index.is_apply_patch(name):
                state["patch"] = {
                    "decoder": ApplyPatchInputDecoder(),
                    "item_id": f"ctc_{call_id}",
                    "call_id": call_id,
                    "output_index": output_index,
                }
            item = {
                "id": f"ctc_{call_id}",
                "type": "custom_tool_call",
                "status": "in_progress",
                "input": "",
                "call_id": call_id,
            }
            self._apply_identity(item, name)
            events.append(self._ev("response.output_item.added",
                                   output_index=output_index, item=item))
        else:
            item = {
                "id": f"fc_{call_id}",
                "type": "function_call",
                "status": "in_progress",
                "arguments": "",
                "call_id": call_id,
            }
            self._apply_identity(item, name)
            events.append(self._ev("response.output_item.added",
                                   output_index=output_index, item=item))
        state["item_added"] = True
        state["item_id"] = item["id"]
        return events

    def _emit_pending_function_args(self, key: str) -> List[Tuple[str, Dict[str, Any]]]:
        state = self._tool_states.get(key)
        if state is None:
            return []
        if (not state["item_added"] or self._tool_input_error
                or self._index.is_shell(state["name"])
                or self._index.is_tool_search(state["name"])):
            return []
        arguments = "".join(state["args_parts"])
        if len(arguments) <= state["args_sent"]:
            return []
        delta = arguments[state["args_sent"]:]
        events: List[Tuple[str, Dict[str, Any]]] = []
        if state["custom"]:
            patch = state.get("patch")
            if patch is not None:
                try:
                    patch_delta = patch["decoder"].push(delta)
                except PatchInputError as exc:
                    events.extend(self._fail_tool_input(
                        str(exc), generic_apply_patch=True))
                    state["args_sent"] = len(arguments)
                    return events
                if patch_delta:
                    events.append(self._ev(
                        "response.custom_tool_call_input.delta",
                        item_id=patch["item_id"],
                        call_id=patch["call_id"],
                        output_index=patch["output_index"],
                        delta=patch_delta))
                state["args_sent"] = len(arguments)
            return events
        events.append(self._ev(
            "response.function_call_arguments.delta",
            item_id=f"fc_{state['call_id']}",
            output_index=state["output_index"],
            delta=delta))
        state["args_sent"] = len(arguments)
        return events

    def _feed_tool_call(self, choice_idx: int, tc: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
        events: List[Tuple[str, Dict[str, Any]]] = []
        tool_idx = _as_int(tc.get("index"))
        key = f"{choice_idx}:{tool_idx}"
        state = self._tool_states.get(key)
        if state is None:
            state = {
                "key": key,
                "output_index": self._alloc_output_index(),
                "call_id": "",
                "name": "",
                "args_parts": [],
                "args_sent": 0,
                "item_added": False,
                "item_id": "",
                "custom": False,
                "item_done": False,
                "args_done": False,
                "identity_conflict": False,
                "patch": None,
            }
            self._tool_states[key] = state
        fn = _dict(tc.get("function"))
        new_id = as_string(tc.get("id"))
        name_chunk = as_string(fn.get("name"))
        new_name = (self._index.canonical_name(name_chunk)
                    if name_chunk else "")
        old_id = state["call_id"]
        old_name = (self._index.canonical_name(state["name"])
                    if state["name"] else "")
        if new_id and old_id and new_id != old_id:
            state["identity_conflict"] = True
        if self._index.is_apply_patch(old_name) or self._index.is_apply_patch(new_name):
            if (state["identity_conflict"]
                    or (new_name and old_name and new_name != old_name)):
                events.extend(self._fail_tool_input(
                    "conflicting apply_patch call identity",
                    generic_apply_patch=True))
                return events
        if new_id and not state["call_id"]:
            state["call_id"] = new_id
        if name_chunk and not state["item_added"]:
            state["name"] = name_chunk
        arguments = fn.get("arguments")
        if arguments is not None and as_string(arguments) != "":
            state["args_parts"].append(
                arguments if isinstance(arguments, str) else as_string(arguments))
        events.extend(self._emit_tool_item(key, False))
        if self._tool_input_error:
            return events
        events.extend(self._emit_pending_function_args(key))
        return events

    # -- finalize / terminal --------------------------------------------

    def _finalize_open_items(self) -> List[Tuple[str, Dict[str, Any]]]:
        events: List[Tuple[str, Dict[str, Any]]] = []
        if self._tool_input_error:
            return events
        msg_indices = sorted(self._msg_item_added.keys(),
                             key=lambda idx: self._msg_output_ix.get(idx, 0))
        for idx in msg_indices:
            events.extend(self._emit_message_item_done(idx))
        if self._reasoning_id:
            events.extend(self._stop_reasoning())
        if not self._tool_states:
            return events
        keys = sorted(self._tool_states.keys(),
                      key=lambda k: (self._tool_states[k]["output_index"], k))
        for key in keys:
            state = self._tool_states[key]
            if state["item_done"]:
                continue
            arguments = "".join(state["args_parts"])
            has_args = len(arguments) > 0
            is_incomplete = incomplete_by_finish_reason(self._finish_reason) is not None
            explicit_tool_finish = self._finish_reason in ("tool_calls", "stop")
            name = self._index.canonical_name(state["name"])
            if name == "":
                single_name, _ok = self._index.single_custom_name()
                if single_name:
                    name = single_name
            if (not self._index.is_apply_patch(name)
                    and self._finish_reason == ""
                    and (not has_args or not _is_valid_json(arguments))):
                continue
            events.extend(self._emit_tool_item(key, True))
            if self._tool_input_error:
                return events
            events.extend(self._emit_pending_function_args(key))
            if self._tool_input_error:
                return events
            call_id = state["call_id"]
            if call_id == "" or state["item_done"]:
                continue
            output_index = state["output_index"]
            tool_status = "incomplete" if is_incomplete else "completed"
            raw_args = arguments if has_args else ""
            final_args = raw_args
            if not has_args and not is_incomplete and explicit_tool_finish:
                final_args = "{}"
            if self._index.is_shell(name):
                try:
                    item = shell_call_item(call_id, final_args, tool_status)
                except ShellActionError as exc:
                    events.extend(self._fail_tool_input(str(exc)))
                    return events
                events.append(self._ev("response.output_item.done",
                                       output_index=output_index, item=item))
                state["item_done"] = True
                state["args_done"] = True
                self._output_items[output_index] = item
                continue
            if self._index.is_tool_search(name):
                item = tool_search_call_item(call_id, raw_args, tool_status)
                events.append(self._ev("response.output_item.done",
                                       output_index=output_index, item=item))
                state["item_done"] = True
                state["args_done"] = True
                self._output_items[output_index] = item
                continue
            if state["custom"]:
                input_text = ""
                patch = state.get("patch")
                if patch is not None:
                    try:
                        tail, input_text = patch["decoder"].finish(final_args)
                    except PatchInputError as exc:
                        events.extend(self._fail_tool_input(
                            str(exc), generic_apply_patch=True))
                        return events
                    if tail:
                        events.append(self._ev(
                            "response.custom_tool_call_input.delta",
                            item_id=patch["item_id"],
                            call_id=patch["call_id"],
                            output_index=patch["output_index"],
                            delta=tail))
                    events.append(self._ev(
                        "response.custom_tool_call_input.done",
                        item_id=patch["item_id"],
                        call_id=patch["call_id"],
                        output_index=patch["output_index"],
                        input=input_text))
                else:
                    input_text = unwrap_custom_tool_input(final_args)
                    events.append(self._ev(
                        "response.custom_tool_call_input.done",
                        item_id=f"ctc_{call_id}",
                        output_index=output_index,
                        input=input_text))
                item = {
                    "id": f"ctc_{call_id}",
                    "type": "custom_tool_call",
                    "status": tool_status,
                    "input": input_text,
                    "call_id": call_id,
                }
                self._apply_identity(item, state["name"])
                events.append(self._ev("response.output_item.done",
                                       output_index=output_index, item=item))
                state["item_done"] = True
                state["args_done"] = True
                self._output_items[output_index] = item
                continue
            events.append(self._ev(
                "response.function_call_arguments.done",
                item_id=f"fc_{call_id}",
                output_index=output_index,
                arguments=final_args))
            item = {
                "id": f"fc_{call_id}",
                "type": "function_call",
                "status": tool_status,
                "arguments": final_args,
                "call_id": call_id,
            }
            self._apply_identity(item, state["name"])
            events.append(self._ev("response.output_item.done",
                                   output_index=output_index, item=item))
            state["item_done"] = True
            state["args_done"] = True
            self._output_items[output_index] = item
        return events

    def _build_terminal(self) -> List[Tuple[str, Dict[str, Any]]]:
        incomplete_details = incomplete_by_finish_reason(self._finish_reason)
        is_incomplete = incomplete_details is not None
        status = "incomplete" if is_incomplete else "completed"
        event_name = "response.incomplete" if is_incomplete else "response.completed"
        output = [self._output_items[i] for i in sorted(self._output_items)]
        tool_types = ("function_call", "custom_tool_call", "shell_call",
                      "tool_search_call")
        has_tool = (self._finish_reason == "tool_calls"
                    or any(item.get("type") in tool_types for item in output))
        response = _response_object(
            self._ensure_response_id(),
            self.served_model or self.model,
            output,
            usage=self.usage if self._usage_seen else None,
            status=status,
            end_turn=not has_tool,
            incomplete_details=incomplete_details,
            created_at=self.created_at,
        )
        if isinstance(self.meta.get("parallel_tool_calls"), bool):
            response["parallel_tool_calls"] = self.meta["parallel_tool_calls"]
        return [self._ev(event_name, response=response)]

    def finish(self) -> List[Tuple[str, Dict[str, Any]]]:
        events: List[Tuple[str, Dict[str, Any]]] = []
        if self._terminal:
            return events
        if not self._started:
            return events
        if self._tool_input_error:
            self._terminal = True
            return events
        events.extend(self._finalize_open_items())
        if self._tool_input_error:
            self._terminal = True
            return events
        active_unfinished = any(
            state["item_added"] and not state["item_done"]
            for state in self._tool_states.values())
        if active_unfinished:
            self._terminal = True
            self._terminal_failed = True
            self.failure_message = "upstream stream ended before tool call completed"
            response = _tool_input_failure_response(
                self._ensure_response_id(), self.failure_message)
            response["error"]["code"] = "server_error"
            events.append(self._ev("response.failed", response=response))
            return events
        has_msg_or_tool = (
            any(item.get("type") != "reasoning"
                for item in self._output_items.values())
            or any(state["item_added"] for state in self._tool_states.values()))
        if not has_msg_or_tool and (not self._reasonings_done
                                    or self._finish_reason == ""):
            self._terminal = True
            return events
        events.extend(self._build_terminal())
        self._terminal = True
        return events

    def failed(self, reason: str) -> List[Tuple[str, Dict[str, Any]]]:
        """Emit a terminal ``response.failed`` event after headers were sent."""
        events: List[Tuple[str, Dict[str, Any]]] = []
        if self._terminal:
            return events
        if not self._started:
            events.extend(self._start_events())
        self._terminal = True
        self._terminal_failed = True
        self.failure_message = reason or "upstream error"
        response = _response_object(
            self._ensure_response_id(),
            self.served_model or self.model,
            [self._output_items[i] for i in sorted(self._output_items)],
            usage=self.usage if self._usage_seen else None,
            status="failed",
            error={"type": "server_error", "code": "server_error",
                   "message": reason or "upstream error", "param": None},
            created_at=self.created_at,
        )
        events.append(self._ev("response.failed", response=response))
        return events

    # -- stream feed -----------------------------------------------------

    def feed(self, obj: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
        events: List[Tuple[str, Dict[str, Any]]] = []
        if self._terminal or self._tool_input_error:
            return events
        if not isinstance(obj, dict):
            return events
        if obj.get("model"):
            self.served_model = str(obj["model"])
        usage = obj.get("usage")
        if isinstance(usage, dict) and usage:
            self.usage.update(usage)
            if any(key in usage for key in (
                    "prompt_tokens", "input_tokens", "completion_tokens",
                    "output_tokens", "total_tokens", "prompt_tokens_details",
                    "completion_tokens_details", "output_tokens_details")):
                self._usage_seen = True
        obj_type = obj.get("object")
        if obj_type not in (None, "") and obj_type != "chat.completion.chunk":
            return events
        choices = obj.get("choices")
        if not isinstance(choices, list):
            return events
        if not self._started:
            # Usage-only / empty-delta chunks are buffered for the terminal
            # usage object, but do not emit response.created yet: keeping the
            # stream unopened preserves the gateway's failover window.
            if not any(_choice_has_payload(c) for c in choices
                       if isinstance(c, dict)):
                return events
            self._init_response(obj)
            events.extend(self._start_events())

        for choice in choices:
            if not isinstance(choice, dict):
                continue
            idx = _as_int(choice.get("index"))
            delta = choice.get("delta")
            if isinstance(delta, dict):
                for text in _collect_object_reasoning_texts(delta):
                    events.extend(self._emit_reasoning_delta(idx, text))
                content = delta.get("content")
                if content is not None:
                    for is_reasoning, seg_text in _iter_content_segments(content):
                        if is_reasoning:
                            events.extend(self._emit_reasoning_delta(idx, seg_text))
                        else:
                            events.extend(self._emit_text_delta(idx, seg_text))
                tool_calls = delta.get("tool_calls")
                if isinstance(tool_calls, list) and tool_calls:
                    if self._reasoning_id:
                        events.extend(self._stop_reasoning())
                    events.extend(self._emit_message_item_done(idx))
                    for tc in tool_calls:
                        if not isinstance(tc, dict):
                            continue
                        if self._tool_input_error:
                            break
                        events.extend(self._feed_tool_call(idx, tc))
                    if self._tool_input_error:
                        break
            if self._tool_input_error:
                break
            finish = choice.get("finish_reason")
            if isinstance(finish, str) and finish:
                self.finish_reason = finish
                self._finish_reason = finish
                events.extend(self._finalize_open_items())
                if self._tool_input_error:
                    break
        return events


def _is_valid_json(text: str) -> bool:
    try:
        json.loads(text)
    except Exception:                                 # noqa: BLE001
        return False
    return True


def _choice_has_payload(choice: Dict[str, Any]) -> bool:
    if choice.get("finish_reason"):
        return True
    delta = choice.get("delta")
    if not isinstance(delta, dict):
        return False
    if delta.get("content"):
        return True
    if _collect_object_reasoning_texts(delta):
        return True
    tool_calls = delta.get("tool_calls")
    return isinstance(tool_calls, list) and bool(tool_calls)
