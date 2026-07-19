# SPDX-FileCopyrightText: 2026 St John Rutherford
# SPDX-License-Identifier: Apache-2.0

import json
import os
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from local_agent import AgentConfig, GeneralPolicy, LLaMAAgent, VectorMemoryManager
from agent_seed import load_archetype_seed
from model_profiles import resolve_model_profile
from policies import PlanningPolicy, ReflectionPolicy
from prompt_budget import PromptBudgeter, estimate_tokens
from reflection_pulse import build_reflection_prompt, sanitize_reflection
from somatic_state import (
    DeviceSnapshot,
    SomaticState,
    classify_snapshot,
    collect_device_snapshot,
    format_raw_snapshot,
)
from tools import list_and_read_path


class AgentTests(unittest.TestCase):
    def config(self, directory: str) -> AgentConfig:
        return AgentConfig(
            memory_dir=Path(directory),
            vector_memory=False,
            save_every_turns=50,
            discover_server=False,
        )

    def test_model_profiles_cover_local_model_families(self):
        cases = {
            "Qwen2.5-3B-Instruct-Q5_K_M.gguf": ("qwen2.5", "chatml", 32_768),
            "Nous-Hermes-2-Mistral-7B-DPO.Q6_K.gguf": ("nous-hermes", "chatml", 32_768),
            "openhermes-2.5-mistral-7b.Q6_K.gguf": ("openhermes", "chatml", 32_768),
            "mistral-7b-instruct-v0.1.Q6_K.gguf": ("mistral-instruct", "mistral-inst", 32_768),
            "phi-2.Q4_K_S.gguf": ("phi2", "phi2", 2_048),
            "wizardcoder-python-7b-v1.0.Q6_K.gguf": ("wizardcoder", "wizardcoder", 16_384),
        }
        for filename, expected in cases.items():
            with self.subTest(filename=filename):
                profile = resolve_model_profile("auto", filename)
                self.assertEqual(
                    (profile.key, profile.prompt_style, profile.context_limit), expected
                )

    def test_seed_is_loaded_once_as_qwen_system_prefix_and_audited(self):
        class Response:
            def raise_for_status(self):
                return None

            def json(self):
                return {"content": "Hello."}

        with tempfile.TemporaryDirectory() as directory, patch(
            "model_client.requests.post", return_value=Response()
        ) as post:
            base = self.config(directory)
            config = AgentConfig(
                **{**base.__dict__, "model_path": "Qwen2.5-3B-Instruct.gguf"}
            )
            agent = LLaMAAgent(config)
            self.assertEqual(agent.seed.name, "emberfinch")
            self.assertEqual(len(agent.seed.sha256), 64)
            self.assertGreater(agent.prompt_budgeter.seed_tokens, 0)
            self.assertEqual(agent.chat("Hello"), "Hello.")

            prompt = post.call_args.kwargs["json"]["prompt"]
            self.assertTrue(prompt.startswith("<|im_start|>system\nYou are Emberfinch"))
            self.assertEqual(
                agent.memory_manager.context_history,
                [("user", "Hello"), ("assistant", "Hello.")],
            )
            archive = json.loads(
                (Path(directory) / "raw_chat_archive.jsonl").read_text(encoding="utf-8")
            )
            self.assertEqual(archive["seed_name"], "emberfinch")
            self.assertEqual(archive["seed_sha256"], agent.seed.sha256)

    def test_seed_can_be_disabled_and_missing_enabled_seed_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            base = self.config(directory)
            disabled = AgentConfig(**{**base.__dict__, "seed_enabled": False})
            agent = LLaMAAgent(disabled)
            self.assertEqual(agent.seed.text, "")
            self.assertIsNone(agent.seed.sha256)

            missing = AgentConfig(
                **{
                    **base.__dict__,
                    "seed_file": Path(directory) / "missing-seed.txt",
                }
            )
            with self.assertRaisesRegex(ValueError, "Could not read archetype seed"):
                LLaMAAgent(missing)

    def test_evaluation_transport_controls_are_opt_in(self):
        class Response:
            def raise_for_status(self):
                return None

            def json(self):
                return {"content": "bounded answer"}

        with tempfile.TemporaryDirectory() as directory, patch(
            "model_client.requests.post", return_value=Response()
        ) as post:
            agent = LLaMAAgent(self.config(directory))
            self.assertEqual(agent._send_prompt("ordinary"), ("bounded answer", True))
            ordinary_payload = post.call_args.kwargs["json"]
            self.assertTrue(ordinary_payload["cache_prompt"])
            self.assertNotIn("seed", ordinary_payload)

            self.assertEqual(
                agent._send_prompt(
                    "evaluation",
                    sampler_seed=314159,
                    cache_prompt=False,
                ),
                ("bounded answer", True),
            )
            evaluation_payload = post.call_args.kwargs["json"]
            self.assertEqual(evaluation_payload["seed"], 314159)
            self.assertFalse(evaluation_payload["cache_prompt"])
            with self.assertRaisesRegex(ValueError, "non-negative"):
                agent._send_prompt("invalid", sampler_seed=-1)

    def test_seed_loader_is_bounded_and_prompt_budget_accounts_for_it(self):
        with tempfile.TemporaryDirectory() as directory:
            seed_path = Path(directory) / "test-seed.txt"
            seed_path.write_text("A concise fixed orientation.", encoding="utf-8")
            seed = load_archetype_seed(seed_path, max_bytes=256)
            self.assertEqual(seed.text, "A concise fixed orientation.")
            self.assertEqual(len(seed.sha256), 64)

            config = AgentConfig(
                memory_dir=Path(directory),
                vector_memory=False,
                context_window_tokens=1_024,
                max_tokens=128,
                prompt_safety_tokens=128,
            )
            result = PromptBudgeter(config, seed_text=seed.text).build(
                GeneralPolicy(), [], "hello", "", ""
            )
            self.assertGreater(result.seed_tokens, 0)
            self.assertLessEqual(result.estimated_tokens, result.max_prompt_tokens)

    def test_somatic_classifier_renders_stable_symbolic_state(self):
        snapshot = DeviceSnapshot(
            observed_at=datetime.now(timezone.utc).isoformat(),
            memory_percent=52.0,
            memory_total_gb=32.0,
            memory_available_gb=15.36,
            battery_percent=74,
            external_power=True,
            charging=True,
            temperature_celsius=61.0,
        )
        state = classify_snapshot(snapshot)
        self.assertEqual(state.memory, "open")
        self.assertEqual(state.thermal, "comfortable")
        self.assertEqual(state.power, "charging")
        self.assertEqual(state.severity, "comfortable")
        self.assertEqual(
            state.phrase,
            "The forge burns steadily. The workbench has room. "
            "The ember is replenishing.",
        )
        self.assertIn("representation=symbolic_device_telemetry", state.prompt_text())
        self.assertIn(
            "memory=open; thermal=comfortable; thermal_source=device_sensor; power=charging",
            state.prompt_text(),
        )

    def test_nvidia_gpu_temperature_is_preferred_when_available(self):
        base = DeviceSnapshot(
            observed_at="2026-07-13T12:00:00+00:00",
            temperature_celsius=None,
        )
        with patch("somatic_state.platform.system", return_value="Windows"), patch(
            "somatic_state._windows_snapshot", return_value=base
        ), patch("somatic_state._nvidia_gpu_temperature", return_value=47.0):
            snapshot = collect_device_snapshot()
        self.assertEqual(snapshot.temperature_celsius, 47.0)
        self.assertEqual(snapshot.temperature_source, "nvidia_gpu")
        self.assertIn("Thermal (NVIDIA GPU): 47.0", format_raw_snapshot(snapshot))

    def test_raw_diagnostics_remain_factual_and_bounded(self):
        snapshot = DeviceSnapshot(
            observed_at="2026-07-13T12:00:00+00:00",
            memory_percent=50.0,
            memory_total_gb=16.0,
            memory_available_gb=8.0,
            battery_percent=40,
            external_power=False,
            charging=False,
            temperature_celsius=55.5,
        )
        rendered = format_raw_snapshot(snapshot)
        self.assertIn("50.0% used", rendered)
        self.assertIn("Battery: 40%; power supply: battery", rendered)
        self.assertIn("55.5", rendered)
        self.assertNotIn("forge", rendered.casefold())

    def test_somatic_monitor_journals_only_canonical_transitions(self):
        observed = datetime.now(timezone.utc).isoformat()
        snapshots = [
            DeviceSnapshot(observed_at=observed, memory_percent=50, battery_percent=60),
            DeviceSnapshot(observed_at=observed, memory_percent=51, battery_percent=59),
            DeviceSnapshot(observed_at=observed, memory_percent=90, battery_percent=9),
        ]
        with tempfile.TemporaryDirectory() as directory, patch(
            "somatic_state.collect_device_snapshot", side_effect=snapshots
        ):
            agent = LLaMAAgent(self.config(directory))
            for _ in snapshots:
                agent.somatic_monitor.sample()
            records = [
                json.loads(line)
                for line in (Path(directory) / "somatic_journal.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual([item["event"] for item in records], ["initial", "transition"])
            self.assertEqual(records[-1]["state"]["severity"], "warning")

    def test_somatic_state_is_explicitly_injected_and_archived(self):
        class Response:
            def raise_for_status(self):
                return None

            def json(self):
                return {"content": "The system sounds steady."}

        state = classify_snapshot(
            DeviceSnapshot(
                observed_at=datetime.now(timezone.utc).isoformat(),
                memory_percent=45,
                external_power=True,
            )
        )
        self.assertIn("overall_alert=unknown", state.prompt_text())
        self.assertIn("known_signal_alert=none", state.prompt_text())
        self.assertIn("coverage=partial", state.prompt_text())
        self.assertNotIn("forge", state.phrase.casefold())
        with tempfile.TemporaryDirectory() as directory, patch(
            "model_client.requests.post", return_value=Response()
        ) as post:
            agent = LLaMAAgent(self.config(directory))
            agent.set_somatic_state(state)
            self.assertEqual(agent.chat("How are things running?"), "The system sounds steady.")
            prompt = post.call_args.kwargs["json"]["prompt"]
            self.assertIn("symbolic physical telemetry from the device hosting", prompt)
            self.assertIn(state.phrase, prompt)
            archive = json.loads(
                (Path(directory) / "raw_chat_archive.jsonl").read_text(encoding="utf-8")
            )
            self.assertEqual(archive["somatic_state_key"], state.state_key)

    def test_stale_somatic_state_is_omitted(self):
        stale = SomaticState(
            memory="open",
            thermal="comfortable",
            power="steady",
            severity="comfortable",
            phrase="The forge burns steadily.",
            observed_at=(datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(),
        )
        with tempfile.TemporaryDirectory() as directory:
            agent = LLaMAAgent(self.config(directory))
            agent.set_somatic_state(stale)
            self.assertIsNone(agent.get_somatic_state())
            self.assertIs(agent.get_somatic_state(include_stale=True), stale)

    def test_reflection_source_uses_only_complete_recent_turns(self):
        history = [
            ("user", "old question"),
            ("assistant", "old answer"),
            ("tool", "secret tool output"),
            ("user", "recent question"),
            ("assistant", "recent answer"),
            ("user", "unfinished question"),
        ]
        prompt = build_reflection_prompt(history, max_turns=1)
        self.assertIn("recent question", prompt)
        self.assertIn("recent answer", prompt)
        self.assertNotIn("old question", prompt)
        self.assertNotIn("secret tool output", prompt)
        self.assertNotIn("unfinished question", prompt)

    def test_ambient_reflection_receives_current_symbolic_device_state(self):
        class Response:
            def raise_for_status(self):
                return None

            def json(self):
                return {"content": "Perhaps steadiness leaves more room for curiosity."}

        state = classify_snapshot(
            DeviceSnapshot(
                observed_at=datetime.now(timezone.utc).isoformat(),
                memory_percent=40,
                external_power=True,
            )
        )
        with tempfile.TemporaryDirectory() as directory, patch(
            "model_client.requests.post", return_value=Response()
        ) as post:
            agent = LLaMAAgent(self.config(directory))
            agent.memory_manager.context_history = [
                ("user", "What does a quiet machine make possible?"),
                ("assistant", "Perhaps it leaves room to notice subtler things."),
            ]
            agent.conversation_count = 1
            agent.set_somatic_state(state)
            record = agent.reflection_engine.trigger()
            self.assertIsNotNone(record)
            prompt = post.call_args.kwargs["json"]["prompt"]
            self.assertIn("<somatic_state_data>", prompt)
            self.assertIn(state.phrase, prompt)
            self.assertIn("never override canonical labels", prompt)
            self.assertEqual(record.somatic_state_key, state.state_key)

    def test_reflection_sanitizer_is_bounded_and_rejects_tools(self):
        reflection = sanitize_reflection("Reflection: " + "word " * 100, 12)
        self.assertIsNotNone(reflection)
        self.assertLessEqual(len(reflection.rstrip("…").split()), 12)
        self.assertIsNone(
            sanitize_reflection('{"tool_called":"web_search","arguments":{}}', 45)
        )
        complete = sanitize_reflection(
            "A complete first possibility remains. "
            "This second observation contains far too many extra words to fit inside the limit.",
            7,
        )
        self.assertEqual(complete, "A complete first possibility remains.")

    def test_manual_reflection_is_journaled_injected_and_expires(self):
        class Response:
            def __init__(self, content):
                self.content = content

            def raise_for_status(self):
                return None

            def json(self):
                return {"content": self.content}

        responses = [
            Response("first answer"),
            Response("Perhaps the unfinished question is where curiosity gathers."),
            Response("next answer"),
        ]
        with tempfile.TemporaryDirectory() as directory, patch(
            "model_client.requests.post", side_effect=responses
        ) as post:
            agent = LLaMAAgent(self.config(directory))
            self.assertEqual(agent.chat("first question"), "first answer")
            history_before = list(agent.memory_manager.context_history)

            record = agent.reflection_engine.trigger(
                sampler_seed=271828,
                cache_prompt=False,
            )
            self.assertIsNotNone(record)
            self.assertEqual(agent.memory_manager.context_history, history_before)
            reflection_payload = post.call_args_list[1].kwargs["json"]
            self.assertEqual(
                reflection_payload["n_predict"], agent.config.reflection_max_tokens
            )
            self.assertEqual(reflection_payload["seed"], 271828)
            self.assertFalse(reflection_payload["cache_prompt"])
            self.assertNotIn("AVAILABLE TOOLS", reflection_payload["prompt"])
            self.assertIn("You are Emberfinch", reflection_payload["prompt"])

            self.assertEqual(agent.chat("continue"), "next answer")
            next_payload = post.call_args_list[2].kwargs["json"]
            self.assertIn("<ambient_reflection>", next_payload["prompt"])
            self.assertIn("unfinished question", next_payload["prompt"])

            archive_records = [
                json.loads(line)
                for line in (Path(directory) / "raw_chat_archive.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(archive_records[-1]["ambient_reflection_ids"], [record.id])

            journal = Path(directory) / "reflection_journal.jsonl"
            saved = json.loads(journal.read_text(encoding="utf-8").strip())
            self.assertEqual(saved["id"], record.id)
            self.assertEqual(saved["trigger"], "manual")
            self.assertEqual(saved["seed_sha256"], agent.seed.sha256)

            agent.conversation_count = record.expires_turn
            self.assertEqual(agent._active_ambient_reflection_text(), "")

    def test_idle_reflection_yields_to_pending_user(self):
        with tempfile.TemporaryDirectory() as directory, patch(
            "model_client.requests.post"
        ) as post:
            agent = LLaMAAgent(self.config(directory))
            agent.user_activity_event.set()
            self.assertIsNone(
                agent.reflection_engine.trigger(trigger="idle", wait_for_agent=False)
            )
            post.assert_not_called()

    def test_enabled_scheduler_generates_after_turn_and_idle_threshold(self):
        class Response:
            def __init__(self, content):
                self.content = content

            def raise_for_status(self):
                return None

            def json(self):
                return {"content": self.content}

        responses = [Response("answer"), Response("Perhaps the boundary is the question.")]
        with tempfile.TemporaryDirectory() as directory, patch(
            "model_client.requests.post", side_effect=responses
        ):
            base = self.config(directory)
            config = AgentConfig(
                **{
                    **base.__dict__,
                    "reflection_pulse_enabled": True,
                    "reflection_pulse_min_turns": 1,
                    "reflection_pulse_max_turns": 1,
                    "reflection_pulse_idle_seconds": 0.01,
                    "reflection_pulse_poll_seconds": 0.01,
                    "reflection_pulse_cooldown_seconds": 10.0,
                }
            )
            agent = LLaMAAgent(config)
            self.assertEqual(agent.chat("question"), "answer")
            self.assertTrue(agent.reflection_engine.start())
            deadline = time.monotonic() + 2.0
            while not agent.ambient_reflections and time.monotonic() < deadline:
                time.sleep(0.01)
            agent.reflection_engine.stop()
            self.assertEqual(len(agent.ambient_reflections), 1)
            self.assertEqual(agent.ambient_reflections[0].trigger, "idle")

    def test_model_prompt_envelopes(self):
        prompt = "Do the task.\n\nAssistant:"
        self.assertTrue(
            resolve_model_profile("auto", "qwen.gguf")
            .format_prompt(prompt)
            .startswith("<|im_start|>user")
        )
        self.assertIn(
            "[INST]",
            resolve_model_profile("auto", "mistral-7b-instruct.gguf").format_prompt(prompt),
        )
        self.assertIn(
            "### Response:",
            resolve_model_profile("auto", "wizardcoder.gguf").format_prompt(prompt),
        )

    def test_phi2_caps_context_and_disables_tools_in_auto_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            config = AgentConfig(
                memory_dir=Path(directory),
                vector_memory=False,
                discover_server=False,
                model_path="phi-2.Q4_K_S.gguf",
                context_window_tokens=16_384,
            )
            agent = LLaMAAgent(config)
            self.assertEqual(agent.model_client.runtime.context_tokens, 2_048)
            self.assertFalse(agent.tools_enabled)

    def test_builder_role_routes_every_request_to_builder_policy(self):
        class Response:
            def raise_for_status(self):
                return None

            def json(self):
                return {"content": "implemented"}

        with tempfile.TemporaryDirectory() as directory, patch(
            "model_client.requests.post", return_value=Response()
        ) as post:
            config = self.config(directory)
            config = AgentConfig(
                **{**config.__dict__, "agent_role": "builder", "model_path": "wizardcoder.gguf"}
            )
            agent = LLaMAAgent(config)
            self.assertEqual(agent.chat("hello"), "implemented")
            payload = post.call_args.kwargs["json"]
            self.assertIn("'Builder' mode", payload["prompt"])
            self.assertIn("### Response:", payload["prompt"])
            self.assertEqual(payload["n_predict"], config.max_tokens)

    def test_tool_parser_requires_json_only(self):
        with tempfile.TemporaryDirectory() as directory:
            agent = LLaMAAgent(self.config(directory))
            self.assertEqual(
                agent._parse_tool_call('{"tool_called":"get_local_time","arguments":{}}')["tool_called"],
                "get_local_time",
            )
            self.assertIsNone(
                agent._parse_tool_call('I might use {"tool_called":"get_local_time","arguments":{}}')
            )
            self.assertIsNone(agent._parse_tool_call('{"tool_called":"x","arguments":[]}'))

    def test_malformed_tool_shaped_response_gets_one_repair(self):
        class Response:
            def __init__(self, content):
                self.content = content

            def raise_for_status(self):
                return None

            def json(self):
                return {"content": self.content}

        responses = [
            Response('{"tool_called":"web_search","arguments":{"query":"known"})'),
            Response("Emberfinch"),
        ]
        with tempfile.TemporaryDirectory() as directory, patch(
            "model_client.requests.post", side_effect=responses
        ) as post:
            agent = LLaMAAgent(self.config(directory))
            self.assertEqual(agent.chat("Recall the known codename"), "Emberfinch")
            self.assertEqual(post.call_count, 2)

    def test_unavailable_web_tool_is_reported_as_failed(self):
        with tempfile.TemporaryDirectory() as directory, patch(
            "agent_core.call_tool", return_value="Web search is unavailable. Install it."
        ):
            agent = LLaMAAgent(self.config(directory))
            agent._active_tool_instructions("search the web")
            _, succeeded = agent._handle_tool_call(
                {"tool_called": "web_search", "arguments": {"query": "x"}}
            )
            self.assertFalse(succeeded)

    def test_tools_are_gated_by_explicit_turn_intent(self):
        with tempfile.TemporaryDirectory() as directory:
            agent = LLaMAAgent(self.config(directory))
            recall = agent._active_tool_instructions("Recall my codename Emberfinch")
            self.assertEqual(recall, "")
            self.assertEqual(agent._turn_allowed_tool_names, set())

            time_prompt = agent._active_tool_instructions("What is the local time?")
            self.assertIn("get_local_time", time_prompt)
            self.assertNotIn("web_search", time_prompt)
            self.assertEqual(agent._turn_allowed_tool_names, {"get_local_time"})

    def test_tool_instructions_are_not_memory(self):
        prompt = GeneralPolicy().generate_prompt([], "hello", "old memory", "trusted tools")
        memory = prompt.split("<retrieved_memory>", 1)[1].split("</retrieved_memory>", 1)[0]
        tools = prompt.split("<tool_instructions>", 1)[1].split("</tool_instructions>", 1)[0]
        self.assertIn("old memory", memory)
        self.assertNotIn("trusted tools", memory)
        self.assertIn("trusted tools", tools)

    def test_json_persistence_round_trip_and_counter(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = VectorMemoryManager(self.config(directory))
            manager.add_exchange("hello", "hi")
            manager.long_term_memory.append({"id": "summary_7", "content": "project alpha"})
            manager.next_id = 8
            self.assertTrue(manager.save_persistent_memory())

            restored = VectorMemoryManager(self.config(directory))
            self.assertEqual(restored.conversation_turns_count, 1)
            self.assertEqual(restored.next_id, 8)
            self.assertEqual(restored.context_history[-1], ("assistant", "hi"))

    def test_lexical_memory_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = VectorMemoryManager(self.config(directory))
            manager.long_term_memory = [
                {"id": "summary_0", "content": "The greenhouse project uses cedar."},
                {"id": "summary_1", "content": "Dinner was pasta."},
            ]
            self.assertIn("greenhouse", manager.get_relevant_context("greenhouse plans"))

    def test_filesystem_allowlist(self):
        with tempfile.TemporaryDirectory() as allowed, tempfile.TemporaryDirectory() as blocked:
            test_file = Path(allowed) / "hello.txt"
            test_file.write_text("safe", encoding="utf-8")
            blocked_file = Path(blocked) / "secret.txt"
            blocked_file.write_text("secret", encoding="utf-8")
            with patch.dict(os.environ, {"AGENT_ALLOWED_PATHS": allowed}):
                self.assertIn("safe", list_and_read_path(str(test_file), "read"))
                self.assertIn("outside the allowed roots", list_and_read_path(str(blocked_file), "read"))

    def test_memory_file_is_json(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = VectorMemoryManager(self.config(directory))
            manager.save_persistent_memory()
            data = json.loads((Path(directory) / "conversation_memory.json").read_text(encoding="utf-8"))
            self.assertEqual(data["schema_version"], 1)

    def test_normal_chat_commits_complete_exchange(self):
        class Response:
            def raise_for_status(self):
                return None

            def json(self):
                return {"content": "Hello back"}

        with tempfile.TemporaryDirectory() as directory, patch(
            "model_client.requests.post", return_value=Response()
        ):
            agent = LLaMAAgent(self.config(directory))
            self.assertEqual(agent.chat("Hello"), "Hello back")
            self.assertEqual(agent.memory_manager.context_history, [("user", "Hello"), ("assistant", "Hello back")])
            archive = json.loads(
                (Path(directory) / "raw_chat_archive.jsonl")
                .read_text(encoding="utf-8")
                .strip()
            )
            self.assertEqual(archive["schema_version"], 1)
            self.assertEqual(archive["turn_index"], 1)
            self.assertEqual(archive["user"], "Hello")
            self.assertEqual(archive["assistant"], "Hello back")
            self.assertEqual(archive["policy"], "General Discussion")
            self.assertIsNone(archive["tool_called"])

    def test_raw_chat_archive_can_be_disabled(self):
        class Response:
            def raise_for_status(self):
                return None

            def json(self):
                return {"content": "private reply"}

        with tempfile.TemporaryDirectory() as directory, patch(
            "model_client.requests.post", return_value=Response()
        ):
            base = self.config(directory)
            config = AgentConfig(**{**base.__dict__, "raw_chat_archive": False})
            agent = LLaMAAgent(config)
            self.assertEqual(agent.chat("private turn"), "private reply")
            self.assertFalse((Path(directory) / "raw_chat_archive.jsonl").exists())

    def test_tool_flow_cleans_temporary_history(self):
        class Response:
            def __init__(self, content):
                self.content = content

            def raise_for_status(self):
                return None

            def json(self):
                return {"content": self.content}

        responses = [
            Response('{"tool_called":"get_local_time","arguments":{}}'),
            Response("It is noon."),
        ]
        with tempfile.TemporaryDirectory() as directory, patch(
            "model_client.requests.post", side_effect=responses
        ), patch("agent_core.call_tool", return_value="12:00"):
            agent = LLaMAAgent(self.config(directory))
            self.assertEqual(agent.chat("What time is it?"), "It is noon.")
            self.assertEqual(
                agent.memory_manager.context_history,
                [("user", "What time is it?"), ("assistant", "It is noon.")],
            )
            trace_path = Path(directory) / "tool_trace.jsonl"
            trace = json.loads(trace_path.read_text(encoding="utf-8").strip())
            self.assertEqual(trace["tool_called"], "get_local_time")
            self.assertTrue(trace["tool_succeeded"])
            self.assertTrue(trace["synthesis_succeeded"])
            archive = json.loads(
                (Path(directory) / "raw_chat_archive.jsonl")
                .read_text(encoding="utf-8")
                .strip()
            )
            self.assertEqual(archive["tool_called"], "get_local_time")

    def test_vector_query_failure_falls_back_to_lexical(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = VectorMemoryManager(self.config(directory))
            manager.long_term_memory = [{"id": "summary_0", "content": "cedar greenhouse"}]
            manager.initialized = True
            with patch.object(manager, "_find_relevant_memory", side_effect=RuntimeError("broken index")):
                context = manager.get_relevant_context("greenhouse")
            self.assertIn("cedar", context)
            self.assertFalse(manager.initialized)

    def test_route_aware_prompt_budget_is_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            config = AgentConfig(
                memory_dir=Path(directory),
                vector_memory=False,
                context_window_tokens=1_024,
                max_tokens=128,
                prompt_safety_tokens=128,
            )
            budgeter = PromptBudgeter(config)
            history = [
                ("user" if index % 2 == 0 else "assistant", f"message {index} " + "h" * 500)
                for index in range(20)
            ]
            memory = "\n".join(f"memory {index} " + "m" * 500 for index in range(10))
            tools = "TOOLS\n" + "t" * 300

            planning = budgeter.build(PlanningPolicy(), history, "current request", memory, tools)
            reflection = budgeter.build(ReflectionPolicy(), history, "current request", memory, tools)

            self.assertLessEqual(planning.estimated_tokens, planning.max_prompt_tokens)
            self.assertLessEqual(reflection.estimated_tokens, reflection.max_prompt_tokens)
            planning_history_tokens = estimate_tokens(str(planning.history))
            reflection_history_tokens = estimate_tokens(str(reflection.history))
            self.assertGreater(planning_history_tokens, reflection_history_tokens)
            self.assertGreater(
                estimate_tokens(reflection.memory_context),
                estimate_tokens(planning.memory_context),
            )
            self.assertIn(planning.tool_instructions, {tools, ""})

    def test_oversized_current_request_keeps_head_and_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            config = AgentConfig(
                memory_dir=Path(directory),
                vector_memory=False,
                context_window_tokens=1_024,
                max_tokens=128,
                prompt_safety_tokens=128,
            )
            request = "BEGIN " + "x" * 10_000 + " END"
            result = PromptBudgeter(config).build(
                GeneralPolicy(), [], request, "", ""
            )
            self.assertLessEqual(result.estimated_tokens, result.max_prompt_tokens)
            self.assertTrue(result.user_input.startswith("BEGIN"))
            self.assertTrue(result.user_input.endswith("END"))


if __name__ == "__main__":
    unittest.main()
