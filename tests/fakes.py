from __future__ import annotations

import math
import operator
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from app.db.models import Chunk, Conversation, Document, Message, Summary, User
from sqlalchemy.sql.elements import BinaryExpression, BooleanClauseList, UnaryExpression


def _cosine_distance(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 1.0
    return 1.0 - (dot / (na * nb))


class _ScalarResult:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    def all(self) -> list[Any]:
        return list(self._rows)


class FakeAsyncSession:
    """Lightweight in-memory AsyncSession for offline API unit tests.

    Supports simple equality filters, ordering, limit/offset, count(), add/delete,
    and cascade deletion on Document and Conversation without requiring Postgres.
    """

    def __init__(self) -> None:
        self.tables: dict[type[Any], list[Any]] = {
            User: [],
            Document: [],
            Chunk: [],
            Summary: [],
            Conversation: [],
            Message: [],
        }

    def add(self, obj: Any) -> None:
        model = type(obj)
        if getattr(obj, "id", None) is None:
            obj.id = uuid4()
        if hasattr(obj, "created_at") and getattr(obj, "created_at", None) is None:
            obj.created_at = datetime.now(UTC)
        if hasattr(obj, "updated_at") and getattr(obj, "updated_at", None) is None:
            obj.updated_at = datetime.now(UTC)
        if isinstance(obj, User) and obj.is_active is None:
            obj.is_active = True
        if isinstance(obj, Document):
            if obj.status is None:
                obj.status = "queued"
            if obj.chunk_count is None:
                obj.chunk_count = 0
        if isinstance(obj, Message) and obj.cached is None:
            obj.cached = False

        bucket = self.tables[model]
        if obj not in bucket:
            bucket.append(obj)

    def add_all(self, objs: Iterable[Any]) -> None:
        for obj in objs:
            self.add(obj)

    async def delete(self, obj: Any) -> None:
        model = type(obj)
        if obj in self.tables[model]:
            self.tables[model].remove(obj)
        if isinstance(obj, Document):
            self.tables[Chunk] = [c for c in self.tables[Chunk] if c.document_id != obj.id]
            self.tables[Summary] = [s for s in self.tables[Summary] if s.document_id != obj.id]
            conv_ids = {c.id for c in self.tables[Conversation] if c.document_id == obj.id}
            self.tables[Conversation] = [
                c for c in self.tables[Conversation] if c.document_id != obj.id
            ]
            self.tables[Message] = [
                m for m in self.tables[Message] if m.conversation_id not in conv_ids
            ]
        elif isinstance(obj, Conversation):
            self.tables[Message] = [m for m in self.tables[Message] if m.conversation_id != obj.id]

    async def commit(self) -> None:
        return None

    async def rollback(self) -> None:
        return None

    async def refresh(self, _obj: Any) -> None:
        return None

    async def execute(self, stmt: Any) -> Any:
        from sqlalchemy.sql.dml import Delete, Update

        if isinstance(stmt, Delete):
            model = stmt.table._annotations["parententity"].class_  # type: ignore[attr-defined]
            remaining = [r for r in self.tables[model] if not _matches(r, stmt.whereclause)]
            self.tables[model] = remaining
            return _ScalarResult([])
        if isinstance(stmt, Update):
            model = stmt.table._annotations["parententity"].class_  # type: ignore[attr-defined]
            for row in self.tables[model]:
                if _matches(row, stmt.whereclause):
                    for col, val in stmt._values.items():  # type: ignore[attr-defined]
                        col_name = col.name if hasattr(col, "name") else str(col)
                        setattr(row, col_name, getattr(val, "value", val))
            return _ScalarResult([])

        # Handle vector similarity query: select(Chunk, distance.label("distance"))
        col_descs = getattr(stmt, "column_descriptions", [])
        if col_descs and col_descs[0].get("entity") is Chunk and len(col_descs) == 2:
            params = stmt.compile().params
            query_vec = next(
                (v for v in params.values() if isinstance(v, list)),
                [],
            )
            matched = [c for c in self.tables[Chunk] if _matches(c, stmt.whereclause)]
            scored = [(c, _cosine_distance(c.embedding, query_vec)) for c in matched]
            scored.sort(key=lambda pair: pair[1])
            limit_val = stmt._limit if getattr(stmt, "_limit", None) is not None else len(scored)
            return _ScalarResult(scored[:limit_val])

        return _ScalarResult([])

    async def scalar(self, stmt: Any) -> Any:
        rows = self._query(stmt)
        return rows[0] if rows else None

    async def scalars(self, stmt: Any) -> _ScalarResult:
        return _ScalarResult(self._query(stmt))

    def _query(self, stmt: Any) -> list[Any]:
        col_descs = stmt.column_descriptions
        first_desc = col_descs[0]

        if "count(" in str(first_desc.get("expr", "")).lower():
            from_objs = stmt.get_final_froms()
            table_name = from_objs[0].name
            model = next(m for m in self.tables if m.__tablename__ == table_name)
            matched = [r for r in self.tables[model] if _matches(r, stmt.whereclause)]
            return [len(matched)]

        entity = first_desc.get("entity")
        if entity is None:
            return []

        rows = [r for r in self.tables[entity] if _matches(r, stmt.whereclause)]

        if getattr(stmt, "_order_by_clauses", None):
            for clause in reversed(stmt._order_by_clauses):
                desc = isinstance(clause, UnaryExpression)
                col = clause.element if desc else clause
                attr = col.name
                rows.sort(key=lambda r, a=attr: getattr(r, a), reverse=desc)

        offset_val = stmt._offset if getattr(stmt, "_offset", None) is not None else 0
        limit_val = stmt._limit if getattr(stmt, "_limit", None) is not None else None
        rows = rows[offset_val:]
        if limit_val is not None:
            rows = rows[:limit_val]

        # Handle single-column projections like select(Document.id)
        expr = first_desc.get("expr")
        if expr is not None and expr is not entity and hasattr(expr, "key"):
            return [getattr(r, expr.key) for r in rows]
        return rows


def _matches(row: Any, clause: Any) -> bool:
    if clause is None:
        return True
    if isinstance(clause, BooleanClauseList):
        if clause.operator == operator.and_:
            return all(_matches(row, sub) for sub in clause.clauses)
        if clause.operator == operator.or_:
            return any(_matches(row, sub) for sub in clause.clauses)
    if isinstance(clause, BinaryExpression):
        attr = clause.left.name
        expected = getattr(clause.right, "value", clause.right)
        actual = getattr(row, attr)
        if clause.operator == operator.eq:
            return bool(actual == expected)
        if clause.operator == operator.ne:
            return bool(actual != expected)
    return True


def make_user_id() -> UUID:
    return uuid4()
