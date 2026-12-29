"""Tool-index and helper layer for the Responses <-> Chat Completions bridge.

This mirrors CLIProxyAPI's ``openai_openai-responses_tools.go`` /
``responses_tool_index.go`` / ``shell_tool.go`` / ``tool_search.go`` and the
apply_patch input decoder.  Keeping it separate from ``responses.py`` lets the
request and response translators share one canonical view of tool names,
namespaces, freeform tools and client-executed tool search.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional, Tuple

__all__ = [
    "ToolDecl",
    "ToolIndex",
    "UnsupportedContentError",
    "ApplyPatchInputDecoder",
    "PatchInputError",
    "ShellActionError",
    "APPLY_PATCH_INSTRUCTIONS",
    "APPLY_PATCH_PARAMETERS",
    "REASONING_UNAVAILABLE",
    "as_string",
    "json_compact",
    "extract_call_id",
    "normalize_tool_call_outputs",
    "align_tool_call_messages",
    "apply_patch_description",
    "apply_patch_is_custom_tool",
    "unwrap_apply_patch_input",
    "unwrap_custom_tool_input",
    "shell_call_item",
    "tool_search_call_item",
    "tool_index_from_meta",
    "incomplete_by_finish_reason",
]

REASONING_UNAVAILABLE = "[reasoning unavailable]"
RESPONSES_CHAT_TOOL_NAME_LIMIT = 64
SHELL_TOOL_NAME = "__cpa_local_shell"
TOOL_SEARCH_TYPE = "tool_search"
TOOL_SEARCH_FUNCTION_NAME = "tool_search"
TOOL_SEARCH_CALL_TYPE = "tool_search_call"
TOOL_SEARCH_OUTPUT_TYPE = "tool_search_output"
TOOL_SEARCH_DEFAULT_PARAMETERS = {
    "type": "object",
    "properties": {"query": {"type": "string"}},
    "required": ["query"],
}

APPLY_PATCH_PARAMETERS = {
    "type": "object",
    "properties": {
        "input": {
            "type": "string",
            "description": "The complete apply_patch patch text.",
        },
    },
    "required": ["input"],
    "additionalProperties": False,
}

APPLY_PATCH_INSTRUCTIONS = """Call this function with a JSON object whose input field contains the complete patch text.
Use the Codex apply_patch format, not a conventional git unified diff.
Start with *** Begin Patch and end with *** End Patch.
Use *** Add File: path, *** Delete File: path, or *** Update File: path.
Every added-file content line starts with +.
For updates, use @@; context lines start with one space, removed lines with -, and added lines with +.
Use *** Move to: path for a rename and *** End of File when required by the patch grammar.
Example input:
*** Begin Patch
*** Update File: src/main.go
@@
-old
+new
*** End Patch"""


class UnsupportedContentError(ValueError):
    """A Responses content part has no Chat Completions representation."""

    def __init__(self, part_type: str):
        self.part_type = part_type
        super().__init__(f"unsupported content part: {part_type}")


class PatchInputError(ValueError):
    """Streamed apply_patch arguments are not a strict ``{"input": "..."}``."""


class ShellActionError(ValueError):
    """A shell_call action failed schema validation."""


# ------------------------------------------------------------------ scalars


def as_string(value: Any) -> str:
    """Approximate gjson/ojson ``Result.String()`` for JSON values."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, (dict, list)):
        return json_compact(value)
    return str(value)


def json_compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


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


def _dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


# ----------------------------------------------------------- call id / order


def extract_call_id(node: Any) -> str:
    """``call_id`` -> ``tool_call_id`` -> ``callId`` -> ``id`` (minus fco_)."""
    if not isinstance(node, dict):
        return ""
    for key in ("call_id", "tool_call_id", "callId"):
        value = as_string(node.get(key)).strip()
        if value:
            return value
    value = as_string(node.get("id")).strip()
    if value.startswith("fco_"):
        return ""
    return value


def _is_codex_delegation_output(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    if as_string(item.get("type")).strip() != "function_call_output":
        return False
    if as_string(item.get("namespace")).strip() != "codex_app":
        return False
    return as_string(item.get("name")).strip() in (
        "create_thread", "send_message_to_thread")


def normalize_tool_call_outputs(items: List[Any]) -> List[Any]:
    """Pair tool outputs missing a call id with pending calls (3-pass match)."""
    if not items:
        return list(items or [])
    normalized = list(items)
    explicit_counts: Dict[str, int] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        if item.get("type") in ("function_call_output", "custom_tool_call_output"):
            cid = extract_call_id(item)
            if cid:
                explicit_counts[cid] = explicit_counts.get(cid, 0) + 1

    pending_ids: List[str] = []
    pending_names: Dict[str, str] = {}
    i = 0
    while i < len(normalized):
        item = normalized[i]
        if not isinstance(item, dict):
            i += 1
            continue
        item_type = item.get("type")
        if item_type in ("function_call", "custom_tool_call"):
            cid = extract_call_id(item)
            if cid:
                pending_ids.append(cid)
                pending_names[cid] = as_string(item.get("name"))
            i += 1
        elif item_type in ("function_call_output", "custom_tool_call_output"):
            start = i
            while (i < len(normalized)
                   and isinstance(normalized[i], dict)
                   and normalized[i].get("type") in (
                       "function_call_output", "custom_tool_call_output")):
                i += 1
            outputs = normalized[start:i]
            if pending_ids:
                used = [False] * len(outputs)
                matched = [-1] * len(pending_ids)

                # Pass 1: exact explicit call id match.
                for p_idx, pid in enumerate(pending_ids):
                    for o_idx, out in enumerate(outputs):
                        if not used[o_idx] and extract_call_id(out) == pid:
                            used[o_idx] = True
                            matched[p_idx] = o_idx
                            explicit_counts[pid] = explicit_counts.get(pid, 0) - 1
                            break

                # Pass 2: name match for outputs without a call id.
                for p_idx, pid in enumerate(pending_ids):
                    if matched[p_idx] >= 0 or explicit_counts.get(pid, 0) > 0:
                        continue
                    expected = pending_names.get(pid, "")
                    if not expected:
                        continue
                    for o_idx, out in enumerate(outputs):
                        if (used[o_idx] or extract_call_id(out) != ""
                                or _is_codex_delegation_output(out)):
                            continue
                        out_name = as_string(out.get("name")).strip()
                        if out_name and out_name == expected:
                            used[o_idx] = True
                            matched[p_idx] = o_idx
                            break

                # Pass 3: FIFO fallback.
                for p_idx, pid in enumerate(pending_ids):
                    if matched[p_idx] >= 0 or explicit_counts.get(pid, 0) > 0:
                        continue
                    for o_idx, out in enumerate(outputs):
                        if (used[o_idx] or extract_call_id(out) != ""
                                or _is_codex_delegation_output(out)):
                            continue
                        out_name = as_string(out.get("name")).strip()
                        expected = pending_names.get(pid, "")
                        if not out_name or not expected or out_name == expected:
                            used[o_idx] = True
                            matched[p_idx] = o_idx
                            break

                remaining: List[str] = []
                for p_idx, pid in enumerate(pending_ids):
                    o_idx = matched[p_idx]
                    if o_idx < 0:
                        remaining.append(pid)
                        continue
                    out = outputs[o_idx]
                    if as_string(out.get("call_id")) != pid:
                        updated = dict(out)
                        updated["call_id"] = pid
                        normalized[start + o_idx] = updated
                pending_ids = remaining
        else:
            i += 1
    return normalized


def align_tool_call_messages(messages: List[Dict[str, Any]],
                             extra_ambiguous_ids: Iterable[str] = ()) -> List[Dict[str, Any]]:
    """Move matching tool results directly after their assistant tool_calls."""
    if len(messages) <= 1:
        return messages
    assistants: List[Tuple[int, List[str], bool]] = []
    assistant_by_call_id: Dict[str, int] = {}
    ambiguous = {str(x).strip() for x in extra_ambiguous_ids
                 if x is not None and str(x).strip()}
    tool_indices: Dict[str, List[int]] = {}
    for i, message in enumerate(messages):
        role = message.get("role")
        if role == "assistant":
            calls = message.get("tool_calls")
            if isinstance(calls, list) and calls:
                call_ids: List[str] = []
                has_empty = False
                for call in calls:
                    cid = as_string(call.get("id")) if isinstance(call, dict) else ""
                    if not cid:
                        ambiguous.add("")
                        has_empty = True
                        continue
                    if cid in assistant_by_call_id:
                        ambiguous.add(cid)
                    assistant_by_call_id[cid] = i
                    call_ids.append(cid)
                if call_ids or has_empty:
                    assistants.append((i, call_ids, has_empty))
        elif role == "tool":
            cid = as_string(message.get("tool_call_id"))
            if not cid:
                ambiguous.add("")
            else:
                tool_indices.setdefault(cid, []).append(i)
                if len(tool_indices[cid]) > 1:
                    ambiguous.add(cid)
    if not assistants:
        return messages

    groups: List[Tuple[int, List[int]]] = []
    for msg_index, call_ids, has_empty in assistants:
        if has_empty:
            continue
        eligible = True
        matched: List[int] = []
        for cid in call_ids:
            if cid in ambiguous:
                eligible = False
                break
            indices = tool_indices.get(cid, [])
            if len(indices) != 1 or indices[0] <= msg_index:
                eligible = False
                break
            matched.append(indices[0])
        if not eligible:
            continue
        matched.sort()
        already = all(tool_idx == msg_index + offset + 1
                      for offset, tool_idx in enumerate(matched))
        if not already:
            groups.append((msg_index, matched))
    if not groups:
        return messages

    moved = set()
    to_insert: Dict[int, List[Dict[str, Any]]] = {}
    for msg_index, matched in groups:
        moved.update(matched)
        to_insert[msg_index] = [messages[idx] for idx in matched]
    reordered: List[Dict[str, Any]] = []
    for i, message in enumerate(messages):
        if i in moved:
            continue
        reordered.append(message)
        if i in to_insert:
            reordered.extend(to_insert[i])
    return reordered


# ------------------------------------------------------------------- tools


class ToolDecl:
    __slots__ = ("tool", "chat_name", "local_name", "namespace",
                 "custom", "shell", "search")

    def __init__(self, tool: Dict[str, Any], chat_name: str, local_name: str,
                 namespace: str, custom: bool, shell: bool, search: bool):
        self.tool = tool
        self.chat_name = chat_name
        self.local_name = local_name
        self.namespace = namespace
        self.custom = custom
        self.shell = shell
        self.search = search


def raw_qualified_name(namespace: str, child: str) -> str:
    child = (child or "").strip()
    namespace = (namespace or "").strip()
    if not child or not namespace or child.startswith("mcp__"):
        return child
    if child == namespace or child.startswith(namespace + "__"):
        return child
    if namespace.endswith("__"):
        return namespace + child
    return namespace + "__" + child


def cap_chat_tool_name(name: str) -> str:
    if len(name) <= RESPONSES_CHAT_TOOL_NAME_LIMIT:
        return name
    truncated = name[-RESPONSES_CHAT_TOOL_NAME_LIMIT:]
    trimmed = truncated.lstrip("_-")
    return trimmed or truncated


def _tool_decl_name(tool: Dict[str, Any]) -> str:
    name = as_string(tool.get("name")).strip()
    if name:
        return name
    return as_string(_dict(tool.get("function")).get("name")).strip()


def _tool_decl_description(tool: Dict[str, Any]) -> str:
    description = as_string(tool.get("description"))
    if description:
        return description
    return as_string(_dict(tool.get("function")).get("description"))


def _tool_decl_parameters(tool: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    for key in ("parameters", "parametersJsonSchema", "input_schema"):
        if key in tool and isinstance(tool.get(key), dict):
            return tool[key]
    fn = _dict(tool.get("function"))
    for key in ("parameters", "parametersJsonSchema"):
        if key in fn and isinstance(fn.get(key), dict):
            return fn[key]
    return None


def _is_client_tool_search_declaration(tool: Any) -> bool:
    if not isinstance(tool, dict):
        return False
    return (as_string(tool.get("type")).strip() == TOOL_SEARCH_TYPE
            and as_string(tool.get("execution")).strip() == "client")


def is_client_tool_search_item(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    execution = as_string(item.get("execution")).strip()
    return execution in ("", "client")


def apply_patch_is_custom_tool(tool: Any) -> bool:
    if not isinstance(tool, dict):
        return False
    return (as_string(tool.get("type")) == "custom"
            and as_string(tool.get("name")).strip() == "apply_patch")


def apply_patch_description(tool: Dict[str, Any]) -> str:
    original = as_string(tool.get("description")).replace(
        "This is a FREEFORM tool, so do not wrap the patch in JSON.", "")
    parts: List[str] = []
    if original.strip():
        parts.append(original)
        parts.append("\n\n")
    parts.append(APPLY_PATCH_INSTRUCTIONS)
    fmt = _dict(tool.get("format"))
    grammar = as_string(fmt.get("definition"))
    if grammar:
        if "*** Environment ID:" in grammar:
            parts.append("\n\nUse *** Environment ID: as specified by the patch grammar.")
        parts.append("\n\nOriginal patch grammar:\n")
        parts.append(grammar)
    return "".join(parts)


def _chat_tool_custom(tool: Dict[str, Any], name: str) -> Dict[str, Any]:
    parameters: Dict[str, Any] = {
        "type": "object",
        "properties": {"input": {"type": "string"}},
        "required": ["input"],
    }
    description = _tool_decl_description(tool)
    if apply_patch_is_custom_tool(tool):
        description = apply_patch_description(tool)
        parameters = APPLY_PATCH_PARAMETERS
    function: Dict[str, Any] = {
        "name": name,
        "description": description,
        "parameters": parameters,
    }
    return {"type": "function", "function": function}


def _chat_tool_function(tool: Dict[str, Any], name: str) -> Dict[str, Any]:
    parameters = _tool_decl_parameters(tool)
    if parameters is None:
        parameters = {}
    function: Dict[str, Any] = {
        "name": name,
        "description": _tool_decl_description(tool),
        "parameters": parameters,
    }
    return {"type": "function", "function": function}


def _chat_tool_shell(name: str) -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": (
                "Request commands to execute in the client-provided local shell "
                "environment. Each commands entry is a complete shell command, "
                "not an argv element."),
            "parameters": {
                "type": "object",
                "properties": {
                    "commands": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                    },
                    "timeout_ms": {"type": "integer", "minimum": 1},
                    "max_output_length": {"type": "integer", "minimum": 1},
                },
                "required": ["commands"],
                "additionalProperties": False,
            },
        },
    }


def _chat_tool_search(tool: Dict[str, Any], name: str) -> Dict[str, Any]:
    description = _tool_decl_description(tool)
    if not description:
        description = "Search for deferred tools and load the matching tools."
    parameters = _tool_decl_parameters(tool)
    if not isinstance(parameters, dict):
        parameters = TOOL_SEARCH_DEFAULT_PARAMETERS
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }


def _collect_declarations(req: Dict[str, Any]) -> List[ToolDecl]:
    declarations: List[ToolDecl] = []

    def emit(tool: Any, namespace: str) -> None:
        if not isinstance(tool, dict):
            return
        kind = as_string(tool.get("type")).strip()
        custom = shell = search = False
        if kind in ("", "function"):
            pass
        elif kind == "custom":
            custom = True
        elif kind == "shell":
            env = _dict(tool.get("environment"))
            if namespace != "" or env.get("type") != "local":
                return
            shell = True
        elif kind == TOOL_SEARCH_TYPE:
            if namespace != "" or not _is_client_tool_search_declaration(tool):
                return
            search = True
        else:
            return
        local_name = _tool_decl_name(tool)
        if shell:
            local_name = SHELL_TOOL_NAME
        elif search:
            local_name = TOOL_SEARCH_FUNCTION_NAME
        if not local_name:
            return
        declarations.append(ToolDecl(
            tool=tool,
            chat_name=cap_chat_tool_name(
                raw_qualified_name(namespace, local_name)),
            local_name=local_name,
            namespace=namespace,
            custom=custom,
            shell=shell,
            search=search,
        ))

    def scan(tools: Any) -> None:
        if not isinstance(tools, list):
            return
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            if as_string(tool.get("type")).strip() == "namespace":
                namespace = as_string(tool.get("name")).strip()
                children = tool.get("tools")
                if isinstance(children, list):
                    for child in children:
                        emit(child, namespace)
                continue
            emit(tool, "")

    scan(req.get("tools"))
    raw_input = req.get("input")
    if isinstance(raw_input, list):
        for item in raw_input:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "additional_tools":
                scan(item.get("tools"))
            elif item_type == TOOL_SEARCH_OUTPUT_TYPE and is_client_tool_search_item(item):
                scan(item.get("tools"))

    # Reserve user identities before assigning synthetic shell/tool_search names.
    reserved = set()
    for decl in declarations:
        if not decl.shell and not decl.search:
            reserved.add(decl.local_name)
            reserved.add(decl.chat_name)
            reserved.add(raw_qualified_name(decl.namespace, decl.local_name))
    shell_name = SHELL_TOOL_NAME
    suffix = 1
    while shell_name in reserved:
        shell_name = f"{SHELL_TOOL_NAME}_{suffix}"
        suffix += 1
    search_name = TOOL_SEARCH_FUNCTION_NAME
    suffix = 1
    while search_name in reserved:
        search_name = f"{TOOL_SEARCH_FUNCTION_NAME}_{suffix}"
        suffix += 1
    for decl in declarations:
        if decl.shell:
            decl.local_name = shell_name
            decl.chat_name = shell_name
        elif decl.search:
            decl.local_name = search_name
            decl.chat_name = search_name

    _disambiguate_chat_tool_names(declarations)
    return declarations


def _disambiguate_chat_tool_names(declarations: List[ToolDecl]) -> None:
    claimed: Dict[str, str] = {}

    def claim(candidate: str, identity: str) -> bool:
        if candidate not in claimed:
            claimed[candidate] = identity
            return True
        return claimed[candidate] == identity

    long_declarations: List[int] = []
    identities: List[str] = []
    local_owners: Dict[str, str] = {}
    ambiguous_local: set = set()
    for i, decl in enumerate(declarations):
        identity = raw_qualified_name(decl.namespace, decl.local_name)
        identities.append(identity)
        if len(identity) > RESPONSES_CHAT_TOOL_NAME_LIMIT:
            long_declarations.append(i)
        else:
            claim(identity, identity)
        local = decl.local_name
        if (not local or local == identity
                or len(local) > RESPONSES_CHAT_TOOL_NAME_LIMIT):
            continue
        if local not in local_owners:
            local_owners[local] = identity
        elif local_owners[local] != "" and local_owners[local] != identity:
            local_owners[local] = ""
    for local, owner in local_owners.items():
        claim(local, owner)
        if owner == "":
            ambiguous_local.add(local)
    for i in long_declarations:
        identity = identities[i]
        name = declarations[i].chat_name
        if name not in ambiguous_local and claim(name, identity):
            continue
        suffix = 1
        while True:
            candidate = cap_chat_tool_name(f"{name}_{suffix}")
            if candidate not in ambiguous_local and claim(candidate, identity):
                declarations[i].chat_name = candidate
                break
            suffix += 1


class ToolIndex:
    """Per-request canonical view of declared Responses tools."""

    def __init__(self, req: Optional[Dict[str, Any]] = None):
        req = req if isinstance(req, dict) else {}
        self.declarations: List[ToolDecl] = _collect_declarations(req)
        self.by_chat: Dict[str, ToolDecl] = {}
        self.by_identity: Dict[Tuple[str, str], str] = {}
        self.by_raw: Dict[str, str] = {}
        self.by_local: Dict[str, str] = {}
        self.custom: set = set()
        for decl in self.declarations:
            identity = (decl.namespace, decl.local_name)
            if identity not in self.by_identity:
                self.by_identity[identity] = decl.chat_name
            raw = raw_qualified_name(decl.namespace, decl.local_name)
            if raw not in self.by_raw:
                self.by_raw[raw] = decl.chat_name
            if decl.chat_name in self.by_chat:
                continue
            self.by_chat[decl.chat_name] = decl
            if decl.local_name in self.by_local:
                self.by_local[decl.local_name] = ""
            else:
                self.by_local[decl.local_name] = decl.chat_name
            if decl.custom:
                self.custom.add(decl.chat_name)

    # -- name resolution -------------------------------------------------

    def namespace_name(self, namespace: str, name: str) -> str:
        chat_name = self.by_identity.get((namespace, name))
        if chat_name is not None:
            return chat_name
        return self.avoid_alias(cap_chat_tool_name(
            raw_qualified_name(namespace, name)))

    def canonical_name(self, name: str) -> str:
        if name in self.by_chat:
            return name
        if name in self.by_raw:
            return self.by_raw[name]
        local = self.by_local.get(name, "")
        if local:
            return local
        return self.avoid_alias(cap_chat_tool_name(name))

    def avoid_alias(self, candidate: str) -> str:
        if candidate not in self.by_chat:
            return candidate
        suffix = 1
        while True:
            variant = cap_chat_tool_name(f"{candidate}_{suffix}")
            if variant not in self.by_chat:
                return variant
            suffix += 1

    def apply_identity(self, item: Dict[str, Any], qualified_name: str) -> None:
        name = (qualified_name or "").strip()
        namespace = ""
        decl = self.by_chat.get(name)
        if decl is not None:
            name, namespace = decl.local_name, decl.namespace
        item["name"] = name
        if namespace:
            item["namespace"] = namespace
        else:
            item.pop("namespace", None)

    def single_custom_name(self) -> Tuple[str, bool]:
        if len(self.custom) == 1:
            for name in self.custom:
                return name, len(self.by_chat) == 1
        return "", False

    # -- classification --------------------------------------------------

    def is_shell(self, name: str) -> bool:
        decl = self.by_chat.get(name)
        return bool(decl and decl.shell)

    def shell_name(self) -> str:
        for decl in self.declarations:
            if decl.shell:
                return decl.chat_name
        return ""

    def is_tool_search(self, name: str) -> bool:
        decl = self.by_chat.get(name)
        return bool(decl and decl.search)

    def tool_search_name(self) -> str:
        for decl in self.declarations:
            if decl.search:
                return decl.chat_name
        return ""

    def is_apply_patch(self, name: str) -> bool:
        decl = self.by_chat.get(name)
        return bool(decl and decl.custom and apply_patch_is_custom_tool(decl.tool))

    # -- chat tool conversion -------------------------------------------

    def chat_tools(self) -> List[Dict[str, Any]]:
        merged: List[Dict[str, Any]] = []
        seen = set()
        for decl in self.declarations:
            if decl.chat_name in seen:
                continue
            if decl.custom:
                tool = _chat_tool_custom(decl.tool, decl.chat_name)
            elif decl.shell:
                tool = _chat_tool_shell(decl.chat_name)
            elif decl.search:
                tool = _chat_tool_search(decl.tool, decl.chat_name)
            else:
                tool = _chat_tool_function(decl.tool, decl.chat_name)
            merged.append(tool)
            seen.add(decl.chat_name)
        return merged

    # -- history rewrites ------------------------------------------------

    def _replay_reserved(self, items: List[Any]) -> set:
        reserved = set(self.by_chat) | set(self.by_raw) | set(self.by_local)
        for item in items:
            if isinstance(item, dict) and item.get("type") in (
                    "function_call", "custom_tool_call"):
                reserved.add(self.canonical_name(as_string(item.get("name"))))
        return reserved

    def shell_history(self, items: List[Any]) -> List[Any]:
        name = self.shell_name()
        if not name:
            reserved = self._replay_reserved(items)
            name = SHELL_TOOL_NAME
            suffix = 1
            while name in reserved:
                name = f"{SHELL_TOOL_NAME}_{suffix}"
                suffix += 1
        out: List[Any] = []
        for item in items:
            if not isinstance(item, dict):
                out.append(item)
                continue
            kind = item.get("type")
            if kind == "shell_call":
                env = _dict(item.get("environment"))
                if "type" in env and as_string(env.get("type")) != "local":
                    out.append(item)
                    continue
                updated = dict(item)
                updated["type"] = "function_call"
                updated["name"] = name
                updated["arguments"] = (
                    json_compact(item.get("action")) if "action" in item else "")
                out.append(updated)
            elif kind == "shell_call_output":
                updated = dict(item)
                updated["type"] = "function_call_output"
                updated["output"] = json_compact(item)
                out.append(updated)
            else:
                out.append(item)
        return out

    def tool_search_history(self, items: List[Any]) -> List[Any]:
        out: Optional[List[Any]] = None
        name = ""

        def resolve_name() -> str:
            nonlocal name
            if name:
                return name
            name = self.tool_search_name()
            if name:
                return name
            reserved = self._replay_reserved(items)
            name = TOOL_SEARCH_FUNCTION_NAME
            suffix = 1
            while name in reserved:
                name = f"{TOOL_SEARCH_FUNCTION_NAME}_{suffix}"
                suffix += 1
            return name

        for i, item in enumerate(items):
            if not isinstance(item, dict):
                if out is not None:
                    out.append(item)
                continue
            kind = item.get("type")
            if (kind not in (TOOL_SEARCH_CALL_TYPE, TOOL_SEARCH_OUTPUT_TYPE)
                    or not is_client_tool_search_item(item)):
                if out is not None:
                    out.append(item)
                continue
            if out is None:
                out = list(items[:i])
            if kind == TOOL_SEARCH_CALL_TYPE:
                call_doc: Dict[str, Any] = {
                    "type": "function_call",
                    "call_id": extract_call_id(item),
                    "name": resolve_name(),
                    "arguments": "{}",
                }
                arguments = item.get("arguments")
                if isinstance(arguments, str) and arguments.strip():
                    call_doc["arguments"] = arguments
                elif isinstance(arguments, dict):
                    call_doc["arguments"] = json_compact(arguments)
                out.append(call_doc)
            else:
                names: List[str] = []
                seen = set()

                def append_name(value: str) -> None:
                    if value and value not in seen:
                        seen.add(value)
                        names.append(value)

                for tool in _list(item.get("tools")):
                    if not isinstance(tool, dict):
                        continue
                    if as_string(tool.get("type")).strip() == "namespace":
                        ns = as_string(tool.get("name")).strip()
                        for child in _list(tool.get("tools")):
                            if isinstance(child, dict):
                                child_name = _tool_decl_name(child)
                                if child_name:
                                    append_name(self.namespace_name(ns, child_name))
                    else:
                        tool_name = _tool_decl_name(tool)
                        if tool_name:
                            append_name(self.canonical_name(tool_name))
                status = as_string(item.get("status")).strip() or "completed"
                summary = {"status": status, "tools": names}
                out.append({
                    "type": "function_call_output",
                    "call_id": extract_call_id(item),
                    "output": json_compact(summary),
                })
        return items if out is None else out


def tool_index_from_meta(meta: Optional[Dict[str, Any]]) -> ToolIndex:
    """Recover the request ToolIndex from conversion metadata."""
    meta = meta if isinstance(meta, dict) else {}
    index = meta.get("tool_index")
    if isinstance(index, ToolIndex):
        return index
    # Backward compatibility for hand-built meta in tests / older callers.
    tool_map = meta.get("tool_map")
    custom_names = set(meta.get("custom_names") or [])
    tools: List[Dict[str, Any]] = []
    namespaces: Dict[str, List[Dict[str, Any]]] = {}
    if isinstance(tool_map, dict):
        for chat_name, info in tool_map.items():
            if not isinstance(info, dict):
                continue
            local = str(info.get("name") or chat_name)
            custom = bool(info.get("custom")) or chat_name in custom_names
            tool = {"type": "custom" if custom else "function", "name": local}
            namespace = info.get("namespace")
            if namespace:
                namespaces.setdefault(str(namespace), []).append(tool)
            else:
                tools.append(tool)
    for namespace, children in namespaces.items():
        tools.append({"type": "namespace", "name": namespace, "tools": children})
    for name in custom_names:
        if not isinstance(tool_map, dict) or name not in tool_map:
            tools.append({"type": "custom", "name": name})
    index = ToolIndex({"tools": tools})
    # Preserve explicit chat names that could not be re-derived (truncation).
    if isinstance(tool_map, dict):
        for chat_name, info in tool_map.items():
            if not isinstance(info, dict) or chat_name in index.by_chat:
                continue
            local = str(info.get("name") or chat_name)
            custom = bool(info.get("custom")) or chat_name in custom_names
            decl = ToolDecl(
                tool={"type": "custom" if custom else "function", "name": local},
                chat_name=str(chat_name),
                local_name=local,
                namespace=str(info.get("namespace") or ""),
                custom=custom,
                shell=False,
                search=False,
            )
            index.declarations.append(decl)
            index.by_chat[decl.chat_name] = decl
            if decl.namespace:
                index.by_identity[(decl.namespace, decl.local_name)] = decl.chat_name
            index.by_raw.setdefault(
                raw_qualified_name(decl.namespace, decl.local_name), decl.chat_name)
            index.by_local[decl.local_name] = decl.chat_name
            if custom:
                index.custom.add(decl.chat_name)
    return index


# ------------------------------------------------------- apply_patch helpers


class _PairsResult:
    __slots__ = ("value",)

    def __init__(self, value: str):
        self.value = value


def _apply_patch_pairs_hook(pairs: List[Tuple[str, Any]]) -> _PairsResult:
    if len(pairs) != 1 or pairs[0][0] != "input":
        raise PatchInputError("apply_patch arguments must contain only one input field")
    value = pairs[0][1]
    if not isinstance(value, str):
        raise PatchInputError("apply_patch input must be a string")
    return _PairsResult(value)


def unwrap_apply_patch_input(arguments: str) -> str:
    """Strictly decode ``{"input": "..."}`` (single field, string value)."""

    def reject_constant(value: str) -> Any:
        raise PatchInputError(f"invalid apply_patch JSON constant: {value}")

    try:
        parsed = json.loads(
            arguments,
            object_pairs_hook=_apply_patch_pairs_hook,
            parse_constant=reject_constant,
        )
    except PatchInputError:
        raise
    except Exception as exc:                          # noqa: BLE001
        raise PatchInputError(f"decode apply_patch arguments: {exc}") from exc
    if not isinstance(parsed, _PairsResult):
        raise PatchInputError("apply_patch arguments must be a JSON object")
    value = parsed.value
    if any(0xD800 <= ord(ch) <= 0xDFFF for ch in value):
        raise PatchInputError("invalid Unicode in apply_patch input")
    return value


class ApplyPatchInputDecoder:
    """Incrementally decode the ``input`` string out of streamed arguments."""

    BEFORE_OBJECT = 0
    BEFORE_KEY = 1
    IN_KEY = 2
    BEFORE_COLON = 3
    BEFORE_VALUE = 4
    IN_VALUE = 5
    AFTER_VALUE = 6
    COMPLETE = 7

    _SPACE = " \t\r\n"
    _HEX = "0123456789abcdefABCDEF"
    _SIMPLE_ESCAPES = {
        '"': '"', "\\": "\\", "/": "/", "b": "\b",
        "f": "\f", "n": "\n", "r": "\r", "t": "\t",
    }

    def __init__(self) -> None:
        self.phase = self.BEFORE_OBJECT
        self.key_raw: List[str] = []
        self.escape_raw: List[str] = []
        self.high_surrogate = 0
        self.chars: List[str] = []
        self.finished = False
        self.err: Optional[PatchInputError] = None

    def _fail(self, message: str) -> None:
        self.err = PatchInputError(message)
        raise self.err

    def input(self) -> str:
        return "".join(self.chars)

    def push(self, fragment: str) -> str:
        if self.err is not None:
            raise self.err
        if self.finished:
            if fragment == "":
                return ""
            self._fail("apply_patch arguments received after completion")
        start = len(self.chars)
        for ch in fragment:
            phase = self.phase
            if phase == self.BEFORE_OBJECT:
                if ch in self._SPACE:
                    continue
                if ch != "{":
                    self._fail("apply_patch arguments must be a JSON object")
                self.phase = self.BEFORE_KEY
            elif phase == self.BEFORE_KEY:
                if ch in self._SPACE:
                    continue
                if ch != '"':
                    self._fail("apply_patch arguments must contain the input field")
                self.key_raw.append(ch)
                self.phase = self.IN_KEY
            elif phase == self.IN_KEY:
                self.key_raw.append(ch)
                if self.escape_raw:
                    self.escape_raw.clear()
                    continue
                if ch == "\\":
                    self.escape_raw.append(ch)
                    continue
                if ord(ch) < 0x20:
                    self._fail("invalid control character in apply_patch input key")
                if ch == '"':
                    try:
                        key = json.loads("".join(self.key_raw))
                    except Exception as exc:          # noqa: BLE001
                        self._fail(f"decode apply_patch input key: {exc}")
                    if key != "input":
                        self._fail("apply_patch arguments must contain the input field")
                    self.key_raw.clear()
                    self.phase = self.BEFORE_COLON
            elif phase == self.BEFORE_COLON:
                if ch in self._SPACE:
                    continue
                if ch != ":":
                    self._fail("apply_patch input key must be followed by a colon")
                self.phase = self.BEFORE_VALUE
            elif phase == self.BEFORE_VALUE:
                if ch in self._SPACE:
                    continue
                if ch != '"':
                    self._fail("apply_patch input must be a string")
                self.phase = self.IN_VALUE
            elif phase == self.IN_VALUE:
                self._consume_value(ch)
            elif phase == self.AFTER_VALUE:
                if ch in self._SPACE:
                    continue
                if ch != "}":
                    self._fail("apply_patch arguments must contain only one input field")
                self.phase = self.COMPLETE
            elif phase == self.COMPLETE:
                if ch not in self._SPACE:
                    self._fail("apply_patch arguments must not contain trailing JSON")
        return "".join(self.chars[start:])

    def _consume_value(self, ch: str) -> None:
        if self.escape_raw:
            self.escape_raw.append(ch)
            if len(self.escape_raw) == 2:
                if self.high_surrogate and ch != "u":
                    self._fail("apply_patch input high surrogate requires a low surrogate")
                if ch == "u":
                    return
                decoded = self._SIMPLE_ESCAPES.get(ch)
                if decoded is None:
                    self._fail("invalid escape in apply_patch input")
                self.chars.append(decoded)
                self.escape_raw.clear()
                return
            if ch not in self._HEX:
                self._fail("invalid Unicode escape in apply_patch input")
            if len(self.escape_raw) < 6:
                return
            code = int("".join(self.escape_raw[2:]), 16)
            self.escape_raw.clear()
            if self.high_surrogate:
                if not 0xDC00 <= code <= 0xDFFF:
                    self._fail("apply_patch input high surrogate requires a low surrogate")
                cp = 0x10000 + ((self.high_surrogate - 0xD800) << 10) + (code - 0xDC00)
                self.chars.append(chr(cp))
                self.high_surrogate = 0
            elif 0xD800 <= code <= 0xDBFF:
                self.high_surrogate = code
            elif 0xDC00 <= code <= 0xDFFF:
                self._fail("unpaired low surrogate in apply_patch input")
            else:
                self.chars.append(chr(code))
            return
        if self.high_surrogate and ch != "\\":
            self._fail("apply_patch input high surrogate requires a low surrogate")
        if ch == "\\":
            self.escape_raw.append(ch)
        elif ch == '"':
            self.phase = self.AFTER_VALUE
        elif ord(ch) < 0x20:
            self._fail("invalid control character in apply_patch input")
        else:
            cp = ord(ch)
            if 0xD800 <= cp <= 0xDFFF:
                self._fail("invalid UTF-8 in apply_patch input")
            self.chars.append(ch)

    def finish(self, arguments: str) -> Tuple[str, str]:
        if self.err is not None:
            raise self.err
        try:
            full_input = unwrap_apply_patch_input(arguments)
        except PatchInputError as exc:
            self.err = exc
            raise
        final = ApplyPatchInputDecoder()
        try:
            final.push(arguments)
        except PatchInputError as exc:
            self.err = exc
            raise
        if self.finished:
            if full_input != self.input():
                self._fail("conflicting apply_patch arguments completion")
            return "", self.input()
        current = self.input()
        if not full_input.startswith(current):
            self._fail("final apply_patch input conflicts with streamed input")
        tail = full_input[len(current):]
        self.chars.extend(list(tail))
        self.finished = True
        self.phase = self.COMPLETE
        self.key_raw.clear()
        self.escape_raw.clear()
        self.high_surrogate = 0
        return tail, self.input()


def unwrap_custom_tool_input(arguments: str) -> str:
    """Pull ``input`` out of ``{"input": ...}``; otherwise return raw arguments.

    Mirrors CLIProxyAPI's ``unwrapCustomToolInput`` (the one used by the OpenAI
    Responses response translator, not ``util.UnwrapResponsesCustomToolInput``).
    """
    if not arguments:
        return arguments or ""
    try:
        parsed = json.loads(arguments)
    except Exception:                                 # noqa: BLE001
        return arguments
    if isinstance(parsed, dict) and "input" in parsed:
        value = parsed["input"]
        if isinstance(value, str):
            return value
        if value is None:
            return "null"
        if isinstance(value, (dict, list)):
            return json_compact(value)
        return as_string(value)
    return arguments


# --------------------------------------------- shell / tool_search items


def _shell_action_valid(action: Any) -> bool:
    if not isinstance(action, dict):
        return False
    commands = action.get("commands")
    if not isinstance(commands, list) or not commands:
        return False
    for command in commands:
        if not isinstance(command, str) or not command.strip():
            return False
    for key, value in action.items():
        if key == "commands":
            continue
        if key in ("timeout_ms", "max_output_length"):
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return False
            if value <= 0 or int(value) != value:
                return False
            continue
        return False
    return True


def shell_call_item(call_id: str, arguments: str, status: str) -> Dict[str, Any]:
    try:
        action = json.loads(arguments)
    except Exception as exc:                          # noqa: BLE001
        raise ShellActionError(
            "invalid shell action: expected nonempty commands strings and "
            "optional positive integer limits") from exc
    if not _shell_action_valid(action):
        raise ShellActionError(
            "invalid shell action: expected nonempty commands strings and "
            "optional positive integer limits")
    return {
        "id": f"sh_{call_id}",
        "type": "shell_call",
        "status": status,
        "call_id": call_id,
        "action": action,
    }


def tool_search_call_item(call_id: str, arguments: str, status: str) -> Dict[str, Any]:
    trimmed = (arguments or "").strip()
    parsed: Any = None
    valid = False
    try:
        parsed = json.loads(trimmed)
        valid = isinstance(parsed, dict)
    except Exception:                                 # noqa: BLE001
        valid = False
    if status == "completed" and not valid:
        status = "incomplete"
    return {
        "id": f"tsc_{call_id}",
        "type": "tool_search_call",
        "status": status,
        "execution": "client",
        "call_id": call_id,
        "arguments": parsed if valid else {},
    }


def incomplete_by_finish_reason(reason: Optional[str]) -> Optional[Dict[str, str]]:
    if reason in ("length", "max_tokens"):
        return {"reason": "max_output_tokens"}
    if reason == "content_filter":
        return {"reason": "content_filter"}
    return None
