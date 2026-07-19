# SPDX-FileCopyrightText: 2026 St John Rutherford
# SPDX-License-Identifier: Apache-2.0

"""Conversation persistence and optional semantic-memory retrieval."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from agent_config import AgentConfig

try:
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer
except Exception as exc:
    faiss = None
    np = None
    SentenceTransformer = None
    VECTOR_IMPORT_ERROR = exc
else:
    VECTOR_IMPORT_ERROR = None

logger = logging.getLogger(__name__)


class VectorMemoryManager:
    """Bounded conversation memory with vector and lexical retrieval."""

    def __init__(self, config: Optional[AgentConfig] = None):
        self.config = config or AgentConfig.from_env()
        self.context_history: List[Tuple[str, str]] = []
        self.long_term_memory: List[Dict[str, Any]] = []
        self.full_history: List[Tuple[str, str]] = []
        self.max_context_messages = self.config.max_context_messages
        self.max_history_messages = self.config.max_history_messages
        self.max_memory_items = self.config.max_memory_items
        self.similarity_threshold = self.config.similarity_threshold
        self.conversation_id = str(datetime.now(timezone.utc).timestamp())
        self.conversation_turns_count = 0
        self.model = None
        self.dimension = 0
        self.index = None
        self.vector_store: Dict[int, Dict[str, Any]] = {}
        self.next_id = 0
        self.initialized = False

        self._initialize_vector_memory()
        self.load_persistent_memory()

    def _initialize_vector_memory(self) -> None:
        if not self.config.vector_memory:
            logger.info("Vector memory disabled; using lexical retrieval")
            return
        if VECTOR_IMPORT_ERROR is not None:
            logger.warning(
                "Vector dependencies unavailable; using lexical retrieval: %s",
                VECTOR_IMPORT_ERROR,
            )
            return
        try:
            self.model = SentenceTransformer(self.config.embedding_model)
            self.dimension = int(self.model.get_sentence_embedding_dimension())
            self.index = faiss.IndexFlatIP(self.dimension)
            self.initialized = True
            logger.info("Vector memory initialized with %s", self.config.embedding_model)
        except Exception as exc:
            logger.warning("Vector memory unavailable; using lexical retrieval: %s", exc)

    @staticmethod
    def _truncate_text(text: str, max_chars: int) -> str:
        return text if len(text) <= max_chars else text[-max_chars:]

    @staticmethod
    def _create_summary_prompt(context: str) -> str:
        return f"""
You are summarizing an AI conversation. Provide a concise summary focusing on the key points and context.

Preserve:
- active topics
- user goals
- decisions
- unresolved questions
- emotional context only where relevant

Do not invent facts.

Conversation:
{context}

Return only the summary.
<END_SUMMARY>"""

    @staticmethod
    def _get_complete_pairs(history: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        complete: List[Tuple[str, str]] = []
        pending_user: Optional[Tuple[str, str]] = None
        for role, content in history:
            if role == "user":
                pending_user = (role, content)
            elif role == "assistant" and pending_user is not None:
                complete.extend([pending_user, (role, content)])
                pending_user = None
        return complete

    def _compress_history(
        self, history: List[Tuple[str, str]]
    ) -> Optional[Dict[str, Any]]:
        complete_pairs = self._get_complete_pairs(history)
        if not complete_pairs:
            return None
        history_text = "\n".join(f"{role}: {content}" for role, content in complete_pairs)
        history_text = self._truncate_text(history_text, 6000)
        logger.info(
            "Compressing history of %d messages (%d chars)",
            len(complete_pairs),
            len(history_text),
        )
        try:
            response = requests.post(
                self.config.api_url,
                json={
                    "prompt": self._create_summary_prompt(history_text),
                    "temperature": 0.3,
                    "max_tokens": 512,
                    "stop": ["<END_SUMMARY>"],
                },
                timeout=self.config.request_timeout,
            )
            response.raise_for_status()
            summary = str(response.json().get("content", "")).strip()
            if not summary:
                raise ValueError("Model returned an empty summary")
        except (requests.RequestException, ValueError, TypeError, json.JSONDecodeError) as exc:
            logger.warning("Failed to generate summary: %s", exc)
            return None

        return {
            "id": f"summary_{self.next_id}",
            "content": summary,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "source_turns": len(complete_pairs),
            "embedding": None,
            "conversation_id": self.conversation_id,
        }

    def _embed_text(self, text: str) -> Any:
        if not self.initialized:
            raise RuntimeError("Vector embedding components are unavailable")
        embedding = self.model.encode(text, normalize_embeddings=True)
        return np.asarray(embedding, dtype=np.float32)

    def _memory_digest(self) -> str:
        payload = [
            {"id": item.get("id"), "content": item.get("content")}
            for item in self.long_term_memory
        ]
        encoded = json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _disable_vector_memory(self, reason: Exception) -> None:
        logger.warning("Vector operation failed; switching to lexical retrieval: %s", reason)
        self.initialized = False
        self.index = None
        self.vector_store = {}

    def add_exchange(self, user_content: str, assistant_content: Optional[str] = None) -> None:
        if assistant_content is None:
            return
        self.context_history.extend(
            [("user", user_content), ("assistant", assistant_content)]
        )
        self.full_history.extend(
            [("user", user_content), ("assistant", assistant_content)]
        )
        self.conversation_turns_count += 1
        self._maintain_context()
        self._maintain_full_history()
        if self.conversation_turns_count % self.config.save_every_turns == 0:
            self.save_persistent_memory()

    def _maintain_context(self) -> None:
        if len(self.context_history) > self.max_context_messages and len(self.context_history) >= 4:
            pair_count = min(len(self.context_history) // 2, 2)
            message_count = pair_count * 2
            complete_pairs = self._get_complete_pairs(self.context_history[:message_count])
            if complete_pairs:
                summary = self._compress_history(complete_pairs)
                if summary:
                    self.long_term_memory.append(summary)
                    if self.initialized:
                        try:
                            embedding = self._embed_text(summary["content"])
                            position = int(self.index.ntotal)
                            self.index.add(embedding.reshape(1, -1).astype("float32"))
                            self.vector_store[position] = summary
                        except Exception as exc:
                            self._disable_vector_memory(exc)
                    self.next_id += 1
                self.context_history = self.context_history[message_count:]

        if len(self.long_term_memory) > self.max_memory_items:
            self.long_term_memory = self.long_term_memory[-self.max_memory_items :]
            self._rebuild_index()

    def _maintain_full_history(self) -> None:
        if len(self.full_history) > self.max_history_messages:
            self.full_history = self.full_history[-self.max_history_messages :]

    def _find_relevant_memory(self, query: str, k: int) -> List[Dict[str, Any]]:
        if not self.initialized or not self.long_term_memory or not self.vector_store:
            return []
        query_embedding = self._embed_text(query).reshape(1, -1)
        scores, indices = self.index.search(
            query_embedding, min(k, len(self.vector_store))
        )
        results = []
        for index, similarity in zip(indices[0], scores[0]):
            if index in self.vector_store and similarity >= self.similarity_threshold:
                result = dict(self.vector_store[index])
                result["similarity"] = float(similarity)
                results.append(result)
        return results[:k]

    def _find_relevant_memory_lexical(
        self, query: str, k: int
    ) -> List[Dict[str, Any]]:
        query_terms = set(re.findall(r"[\w'-]{2,}", query.casefold()))
        if not query_terms:
            return []
        scored = []
        for position, item in enumerate(self.long_term_memory):
            content_terms = set(
                re.findall(r"[\w'-]{2,}", str(item.get("content", "")).casefold())
            )
            overlap = len(query_terms & content_terms)
            if overlap:
                scored.append((overlap / len(query_terms), position, item))
        scored.sort(key=lambda value: (value[0], value[1]), reverse=True)
        return [dict(item, similarity=score) for score, _, item in scored[:k]]

    def get_relevant_context(self, current_user_input: str, top_k: int = 5) -> str:
        if self.initialized:
            try:
                memories = self._find_relevant_memory(current_user_input, top_k)
            except Exception as exc:
                self._disable_vector_memory(exc)
                memories = self._find_relevant_memory_lexical(current_user_input, top_k)
        else:
            memories = self._find_relevant_memory_lexical(current_user_input, top_k)
        return "\n".join(f"Background memory: {item['content']}" for item in memories)

    @staticmethod
    def _atomic_write_json(path: Path, data: Any) -> None:
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)

    @staticmethod
    def _valid_history(value: Any, max_items: int) -> List[Tuple[str, str]]:
        if not isinstance(value, list):
            return []
        history = []
        for item in value:
            if (
                isinstance(item, (list, tuple))
                and len(item) == 2
                and item[0] in {"user", "assistant"}
                and isinstance(item[1], str)
            ):
                history.append((item[0], item[1][:100_000]))
        return history[-max_items:]

    def save_persistent_memory(self) -> bool:
        try:
            self.config.memory_dir.mkdir(parents=True, exist_ok=True)
            self._atomic_write_json(
                self.config.persistence_file,
                {
                    "schema_version": 1,
                    "context_history": self.context_history,
                    "long_term_memory": self.long_term_memory,
                    "full_history": self.full_history,
                    "conversation_id": self.conversation_id,
                    "next_id": self.next_id,
                    "conversation_turns_count": self.conversation_turns_count,
                },
            )
            self._save_vector_cache()
            logger.info("Memory successfully saved to disk")
            return True
        except (OSError, TypeError, ValueError) as exc:
            logger.error("Failed to save memory: %s", exc)
            return False

    def _save_vector_cache(self) -> None:
        if not self.initialized:
            return
        try:
            temporary = self.config.faiss_index_file.with_name(
                self.config.faiss_index_file.name + ".tmp"
            )
            faiss.write_index(self.index, str(temporary))
            os.replace(temporary, self.config.faiss_index_file)
            self._atomic_write_json(
                self.config.faiss_meta_file,
                {
                    "embedding_model": self.config.embedding_model,
                    "dimension": self.dimension,
                    "memory_digest": self._memory_digest(),
                    "vector_store": {
                        str(key): value for key, value in self.vector_store.items()
                    },
                    "next_id": self.next_id,
                },
            )
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            logger.warning("Memory JSON saved, but vector cache was not saved: %s", exc)

    def load_persistent_memory(self) -> bool:
        try:
            if not self.config.persistence_file.exists():
                legacy = self.config.memory_dir / "conversation_memory.pkl"
                if legacy.exists():
                    logger.warning(
                        "Legacy pickle memory was not loaded for safety. See README.md."
                    )
                logger.info("No existing memory found, starting fresh")
                return False
            if self.config.persistence_file.stat().st_size > 50_000_000:
                raise ValueError("Memory file exceeds the 50 MB safety limit")
            with self.config.persistence_file.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            if not isinstance(data, dict) or data.get("schema_version") != 1:
                raise ValueError("Unsupported memory file schema")
            self._restore_json_state(data)
            self._restore_vector_cache()
            logger.info("Persistent memory loaded successfully")
            return True
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            logger.error("Failed to load memory; starting with empty state: %s", exc)
            return False

    def _restore_json_state(self, data: Dict[str, Any]) -> None:
        self.context_history = self._valid_history(
            data.get("context_history"), self.max_context_messages
        )
        raw_memory = data.get("long_term_memory", [])
        self.long_term_memory = (
            [
                item
                for item in raw_memory
                if isinstance(item, dict) and isinstance(item.get("content"), str)
            ][-self.max_memory_items :]
            if isinstance(raw_memory, list)
            else []
        )
        self.full_history = self._valid_history(
            data.get("full_history"), self.max_history_messages
        )
        self.conversation_id = str(data.get("conversation_id", self.conversation_id))
        stored_next_id = max(0, int(data.get("next_id", 0)))
        self.next_id = max(stored_next_id, self._recover_next_id())
        self.conversation_turns_count = max(
            0, int(data.get("conversation_turns_count", 0))
        )

    def _restore_vector_cache(self) -> None:
        if self.initialized and self.config.faiss_index_file.exists():
            try:
                self.index = faiss.read_index(str(self.config.faiss_index_file))
                with self.config.faiss_meta_file.open("r", encoding="utf-8") as handle:
                    metadata = json.load(handle)
                if (
                    metadata.get("embedding_model") != self.config.embedding_model
                    or int(metadata.get("dimension", -1)) != self.dimension
                    or int(self.index.d) != self.dimension
                    or metadata.get("memory_digest") != self._memory_digest()
                ):
                    raise ValueError("Embedding configuration changed")
                self.vector_store = {
                    int(key): value
                    for key, value in metadata.get("vector_store", {}).items()
                    if isinstance(value, dict)
                }
            except (OSError, ValueError, TypeError, json.JSONDecodeError, RuntimeError) as exc:
                logger.warning("Could not restore vector index; rebuilding: %s", exc)
                self._rebuild_index()

        expected = len(self.long_term_memory)
        if self.initialized and (
            self.index.ntotal != expected or len(self.vector_store) != expected
        ):
            logger.warning("Memory/index mismatch; rebuilding vector index")
            self._rebuild_index()

    def _recover_next_id(self) -> int:
        ids = []
        for item in self.long_term_memory:
            match = re.fullmatch(r"summary_(\d+)", str(item.get("id", "")))
            if match:
                ids.append(int(match.group(1)))
        return max(ids, default=-1) + 1

    def _rebuild_index(self) -> None:
        if not self.initialized:
            return
        logger.info("Rebuilding FAISS index")
        self.index = faiss.IndexFlatIP(self.dimension)
        self.vector_store = {}
        for position, item in enumerate(self.long_term_memory):
            try:
                embedding = self._embed_text(item["content"]).reshape(1, -1)
                self.index.add(embedding.astype("float32"))
                self.vector_store[position] = item
            except Exception as exc:
                self._disable_vector_memory(exc)
                return
        logger.info("FAISS index rebuilt with %d items", self.index.ntotal)
