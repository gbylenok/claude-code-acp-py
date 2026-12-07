"""Regression coverage for ACP 1.x messages and model configuration."""

from unittest.mock import AsyncMock

import pytest
from acp.schema import SessionNotification
from claude_agent_sdk import AssistantMessage, TextBlock, ThinkingBlock, ToolResultBlock, ToolUseBlock
from claude_agent_sdk.types import StreamEvent

from claude_code_acp.acp_client import AcpClient
from claude_code_acp.agent import ClaudeAcpAgent, Session


@pytest.mark.asyncio
async def test_assistant_updates_serialize_for_acp_client():
    agent = ClaudeAcpAgent()
    agent._conn = AsyncMock()
    session = Session(session_id="test", cwd="/tmp")
    await agent._handle_assistant_message(
        "test",
        AssistantMessage(
            model="sonnet",
            content=[
                TextBlock(text="Hello"),
                ThinkingBlock(thinking="Thinking", signature="signature"),
                ToolUseBlock(id="tool-1", name="Read", input={"file_path": "/tmp/file"}),
                ToolResultBlock(tool_use_id="tool-1", content="File content"),
            ],
        ),
        session,
    )
    updates = [
        SessionNotification(session_id=call.args[0], update=call.args[1]).model_dump(
            by_alias=True, exclude_none=True
        )["update"]
        for call in agent._conn.session_update.await_args_list
    ]
    assert [update["sessionUpdate"] for update in updates] == [
        "agent_message_chunk", "agent_thought_chunk", "tool_call", "tool_call_update"
    ]
    assert updates[0]["content"] == {"type": "text", "text": "Hello"}
    assert updates[2]["toolCallId"] == "tool-1"
    assert updates[3]["status"] == "completed"
    assert updates[3]["rawOutput"] == "File content"


@pytest.mark.asyncio
async def test_streamed_updates_serialize_for_acp_client():
    agent = ClaudeAcpAgent()
    agent._conn = AsyncMock()
    agent._sessions["test"] = Session(session_id="test", cwd="/tmp")
    for delta in [
        {"type": "text_delta", "text": "Hello"},
        {"type": "thinking_delta", "thinking": "Thinking"},
    ]:
        await agent._handle_stream_event(
            "test", StreamEvent(uuid="event", session_id="test", event={
                "type": "content_block_delta", "delta": delta
            })
        )
    assert [call.args[1].session_update for call in agent._conn.session_update.await_args_list] == [
        "agent_message_chunk", "agent_thought_chunk"
    ]
    assert agent._sessions["test"].streamed_text == "Hello"


@pytest.mark.asyncio
async def test_model_configuration_round_trip(monkeypatch):
    agent = ClaudeAcpAgent()
    monkeypatch.setattr(agent, "_get_server_info", AsyncMock(return_value={"models": [
        {"value": "sonnet", "displayName": "Sonnet"},
        {"value": "opus", "displayName": "Opus"},
    ]}))
    session = await agent.new_session(cwd="/tmp", mcp_servers=[])
    option = session.config_options[0]
    assert option.id == "model"
    assert option.category == "model"
    assert option.current_value == "sonnet"
    assert [item.value for item in option.options] == ["sonnet", "opus"]

    client = AcpClient()
    client._connection = AsyncMock()
    client._session_id = session.session_id
    await client.set_model("opus")
    kwargs = client._connection.set_config_option.await_args.kwargs
    response = await agent.set_config_option(**kwargs)
    assert agent._sessions[session.session_id].model == "opus"
    assert response.config_options[0].current_value == "opus"


@pytest.mark.asyncio
async def test_pending_model_uses_configuration_api():
    client = AcpClient()
    await client.set_model("opus")
    client._connection = AsyncMock()
    client._connection.new_session.return_value.session_id = "test"
    await client.new_session()
    client._connection.set_config_option.assert_awaited_once_with(
        config_id="model", value="opus", session_id="test"
    )
    assert client._pending_model is None


@pytest.mark.asyncio
async def test_configuration_rejects_invalid_requests():
    agent = ClaudeAcpAgent()
    agent._sessions["test"] = Session(session_id="test", cwd="/tmp")
    with pytest.raises(ValueError, match="Session not found"):
        await agent.set_config_option(config_id="model", session_id="missing", value="opus")
    with pytest.raises(ValueError, match="Unsupported configuration"):
        await agent.set_config_option(config_id="unknown", session_id="test", value="opus")
    with pytest.raises(ValueError, match="Unsupported configuration"):
        await agent.set_config_option(config_id="model", session_id="test", value=True)


@pytest.mark.asyncio
async def test_available_commands_serialize_for_acp_client():
    agent = ClaudeAcpAgent()
    agent._conn = AsyncMock()
    await agent._send_available_commands("test", {"commands": [
        {"name": "review", "description": "Review changes", "argumentHint": "path"},
        {"name": "login", "description": "Log in"},
    ]})
    call = agent._conn.session_update.await_args
    payload = SessionNotification(session_id=call.args[0], update=call.args[1]).model_dump(
        by_alias=True, exclude_none=True
    )
    assert payload["update"]["sessionUpdate"] == "available_commands_update"
    assert payload["update"]["availableCommands"] == [
        {"name": "review", "description": "Review changes", "input": {"hint": "path"}}
    ]
