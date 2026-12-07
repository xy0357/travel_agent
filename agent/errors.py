"""错误类型与进程退出码。后续阶段会在此补充更多框架错误。"""

EXIT_OK = 0
EXIT_CONFIG = 2
EXIT_INTERNAL = 3
EXIT_EXTERNAL = 4


class AgentError(Exception):
    """所有框架层异常的基类。"""


class ConfigError(AgentError):
    """配置缺失或非法。"""


class MessageSequenceError(AgentError):
    """消息序列违反不变量。"""


class ToolNameConflictError(AgentError):
    """两个 Provider 注册了同名工具。"""


class BudgetExceededError(AgentError):
    """token 预算耗尽。"""


class OutputSchemaError(AgentError):
    """输出无法通过 Schema 校验。"""


def validate_messages(messages: list[dict]) -> None:
    """校验五条不变量。失败抛 MessageSequenceError（框架层错误，直接终止）。
        I1 messages[0]=system, messages[1]=user
        I2 每条 role=tool 之前必须存在含 tool_calls 的 assistant 消息
        I3 tool.tool_call_id 必须与某个 assistant.tool_calls[i].id 精确相等
        I4 一次 assistant 的每个 tool_calls[i] 都有且仅有一条 tool 消息
        I5 含 tool_calls 的 assistant 与随后的 tool 之间不得插入其它消息
    """
    if len(messages) < 2:
        raise MessageSequenceError("消息序列至少应包含 system 与 user 两条消息")
    if not isinstance(messages[0], dict) or messages[0].get("role") != "system":
        raise MessageSequenceError("I1:首条必须是 system")
    if not isinstance(messages[1], dict) or messages[1].get("role") != "user":
        raise MessageSequenceError("I1:第二条必须是 user")

    pending: dict[str, int] = {}
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise MessageSequenceError(f"消息 {index} 必须是对象")
        role = message.get("role")
        if role == "assistant":
            if pending:
                raise MessageSequenceError("I5:工具调用未完成前不能插入 assistant")
            for call in message.get("tool_calls") or []:
                call_id = call.get("id") if isinstance(call, dict) else getattr(call, "id", None)
                if not call_id or str(call_id) in pending:
                    raise MessageSequenceError("I4:assistant.tool_calls 中的 id 必须唯一且非空")
                pending[str(call_id)] = 0
        elif role == "tool":
            if not pending:
                raise MessageSequenceError("I2:tool 消息前必须存在含 tool_calls 的 assistant")
            call_id = message.get("tool_call_id")
            if call_id not in pending:
                raise MessageSequenceError("I3:tool_call_id 未匹配 assistant.tool_calls")
            if pending[call_id]:
                raise MessageSequenceError("I4:每个 tool_call_id 只能对应一条 tool 消息")
            pending[call_id] = 1
            if all(count == 1 for count in pending.values()):
                pending.clear()
        elif pending:
            raise MessageSequenceError("I5:assistant tool_calls 与 tool 消息之间不能插入其它消息")

    # A run may be interrupted by a guard after the assistant call but before
    # its tool results are written. The next model request is still forbidden.
    if pending:
        missing = ", ".join(call_id for call_id, count in pending.items() if count == 0)
        raise MessageSequenceError(f"I4:assistant.tool_calls 缺少 tool 回填: {missing}")
