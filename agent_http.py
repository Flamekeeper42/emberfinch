# SPDX-FileCopyrightText: 2026 St John Rutherford
# SPDX-License-Identifier: Apache-2.0

"""Bounded HTTP transport for the local agent."""

from __future__ import annotations

import hmac
import json
import logging
import os
import signal
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict

from agent_core import LLaMAAgent

logger = logging.getLogger(__name__)


def serve_http(agent: LLaMAAgent, host: str, port: int) -> None:
    """Serve authenticated JSON chat and health endpoints."""
    token = os.getenv("AGENT_API_TOKEN", "")
    if host not in {"127.0.0.1", "::1", "localhost"} and not token:
        raise ValueError("AGENT_API_TOKEN is required when binding beyond loopback")
    if not 1 <= port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    chat_lock = threading.Lock()

    class AgentHandler(BaseHTTPRequestHandler):
        server_version = "LocalAgent/1"

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            if not token:
                return True
            supplied = self.headers.get("Authorization", "")
            return hmac.compare_digest(supplied, f"Bearer {token}")

        def do_GET(self) -> None:
            if self.path == "/health":
                somatic_state = agent.get_somatic_state()
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model_profile": agent.model_client.runtime.profile.key,
                        "agent_role": agent.config.agent_role,
                        "context_tokens": agent.model_client.runtime.context_tokens,
                        "tools_enabled": agent.tools_enabled,
                        "seed": (
                            {
                                "name": agent.seed.name,
                                "sha256": agent.seed.sha256,
                            }
                            if agent.seed.sha256
                            else None
                        ),
                        "reflection_pulse_enabled": agent.config.reflection_pulse_enabled,
                        "somatic_monitor_enabled": agent.config.somatic_monitor_enabled,
                        "somatic_state": (
                            {
                                "key": somatic_state.state_key,
                                "severity": somatic_state.severity,
                                "age_seconds": somatic_state.age_seconds(),
                            }
                            if somatic_state
                            else None
                        ),
                        "active_reflections": len(
                            [
                                item
                                for item in agent.ambient_reflections
                                if item.is_active(agent.conversation_count)
                            ]
                        ),
                    },
                )
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/chat":
                self._send_json(404, {"error": "not found"})
                return
            if self.headers.get_content_type() != "application/json":
                self._send_json(415, {"error": "content type must be application/json"})
                return
            if not self._authorized():
                self._send_json(401, {"error": "unauthorized"})
                return
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "invalid content length"})
                return
            if not 0 < content_length <= 1_000_000:
                self._send_json(413, {"error": "request body must be 1-1000000 bytes"})
                return
            try:
                data = json.loads(self.rfile.read(content_length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, {"error": "body must be valid UTF-8 JSON"})
                return
            message = data.get("message") if isinstance(data, dict) else None
            if not isinstance(message, str) or not message.strip() or len(message) > 100_000:
                self._send_json(
                    400,
                    {"error": "message must be a non-empty string under 100000 characters"},
                )
                return
            try:
                with chat_lock:
                    response = agent.chat(message)
                self._send_json(200, {"response": response})
            except Exception:
                logger.exception("HTTP chat request failed")
                self._send_json(500, {"error": "chat request failed"})

        def log_message(self, message_format: str, *args: Any) -> None:
            logger.info("HTTP %s - %s", self.address_string(), message_format % args)

    server = ThreadingHTTPServer((host, port), AgentHandler)
    logger.info("Agent API listening on http://%s:%d", host, port)
    previous_sigterm = None
    if hasattr(signal, "SIGTERM") and threading.current_thread() is threading.main_thread():
        previous_sigterm = signal.getsignal(signal.SIGTERM)

        def stop_server(*_: Any) -> None:
            threading.Thread(target=server.shutdown, daemon=True).start()

        signal.signal(signal.SIGTERM, stop_server)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if previous_sigterm is not None:
            signal.signal(signal.SIGTERM, previous_sigterm)
