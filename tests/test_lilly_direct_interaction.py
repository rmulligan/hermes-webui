from __future__ import annotations

import json
import types


def test_lilly_direct_interaction_marker_is_metadata_only(monkeypatch, tmp_path):
    from api import routes

    marker_path = tmp_path / "direct_interaction.json"
    monkeypatch.setenv("LILLY_DIRECT_INTERACTION_STATE_PATH", str(marker_path))
    monkeypatch.setenv("LILLY_DIRECT_INTERACTION_TTL_SECONDS", "300")

    routes._record_lilly_direct_interaction(
        source="web_ui",
        identity="ryan",
        confidence=0.9,
    )

    data = json.loads(marker_path.read_text(encoding="utf-8"))
    assert data["active"] is True
    assert data["source"] == "web_ui"
    assert data["identity"] == "ryan"
    assert data["ttl_seconds"] == 300.0
    assert data["confidence"] == 0.9
    assert data["last_interaction_at"]
    assert set(data) == {
        "active",
        "source",
        "identity",
        "last_interaction_at",
        "ttl_seconds",
        "confidence",
    }

    serialized = json.dumps(data)
    assert "hello from the browser" not in serialized
    assert "session_id" not in serialized
    assert "prompt" not in serialized


def test_webui_chat_start_records_lilly_direct_interaction(monkeypatch, tmp_path):
    from api import routes

    fake_session = types.SimpleNamespace(
        session_id="sid-lilly-webui",
        profile="default",
        workspace=str(tmp_path),
        model="opus",
        model_provider="anthropic",
        messages=[],
        context_messages=[],
        pending_user_message=None,
    )

    monkeypatch.setattr(routes, "_get_or_materialize_session", lambda sid: fake_session)
    monkeypatch.setattr(routes, "_profiles_match", lambda left, right: left == right)
    monkeypatch.setattr(routes, "_normalize_chat_attachments", lambda raw: [])
    monkeypatch.setattr(routes, "_resolve_chat_workspace_with_recovery", lambda s, requested: str(tmp_path))
    monkeypatch.setattr(routes, "_read_profile_model_config", lambda s, provider: (provider, s.model))
    monkeypatch.setattr(
        routes,
        "_resolve_compatible_session_model_state",
        lambda model, provider, **kwargs: (model, provider, model),
    )

    recorded = []
    monkeypatch.setattr(routes, "_record_lilly_direct_interaction", lambda **kw: recorded.append(kw))

    def fake_start_run(*args, **kwargs):
        assert kwargs["source"] == "webui"
        assert kwargs["route"] == "/api/chat/start"
        return {"_status": 200, "stream_id": "stream-lilly"}

    monkeypatch.setattr(routes, "_start_run", fake_start_run)
    monkeypatch.setattr(routes, "j", lambda handler, payload, status=200, **kwargs: {"status": status, "payload": payload})

    result = routes._handle_chat_start(
        object(),
        {
            "session_id": fake_session.session_id,
            "message": "hello from the browser",
            "workspace": str(tmp_path),
            "model": fake_session.model,
            "model_provider": fake_session.model_provider,
        },
    )

    assert result["status"] == 200
    assert recorded == [{"source": "web_ui", "identity": "ryan"}]


def test_server_side_wakeup_does_not_record_webui_direct_interaction(monkeypatch, tmp_path):
    from api import routes

    fake_session = types.SimpleNamespace(
        session_id="sid-lilly-wakeup",
        profile="default",
        workspace=str(tmp_path),
        model="opus",
        model_provider="anthropic",
    )

    monkeypatch.setattr(routes, "get_session", lambda sid: fake_session)
    monkeypatch.setattr(routes, "_resolve_chat_workspace_with_recovery", lambda s, requested: str(tmp_path))
    monkeypatch.setattr(routes, "_read_profile_model_config", lambda s, provider: (provider, s.model))
    monkeypatch.setattr(
        routes,
        "_resolve_compatible_session_model_state",
        lambda model, provider, **kwargs: (model, provider, model),
    )

    recorded = []
    monkeypatch.setattr(routes, "_record_lilly_direct_interaction", lambda **kw: recorded.append(kw))
    monkeypatch.setattr(
        routes,
        "_start_run",
        lambda *args, **kwargs: {"_status": 200, "stream_id": "stream-wakeup"},
    )

    import api.background_process as bp_mod

    monkeypatch.setattr(bp_mod, "get_session_channel", lambda sid: None)

    response = routes.start_session_turn(fake_session.session_id, "[IMPORTANT: process complete]")

    assert response["_status"] == 200
    assert recorded == []
