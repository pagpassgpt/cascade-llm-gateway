"""Virtual API keys hashed at rest."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

from cascade.errors import AuthError, ForbiddenError
from cascade.hashing import constant_time_equals, hash_api_key
from cascade.ids import key_prefix, new_id, new_virtual_key
from cascade.store.base import Store


@dataclass
class KeyRecord:
    id: str
    team_id: str
    name: str
    prefix: str
    key_hash: str
    rpm: int | None = None
    tpm: int | None = None
    hard_budget_usd: float | None = None
    disabled: bool = False

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str) -> KeyRecord:
        return cls(**json.loads(raw))


@dataclass(frozen=True)
class Principal:
    key: KeyRecord
    team_id: str


class KeyService:
    HASH_INDEX = "keys:by_hash"
    ID_INDEX = "keys:by_id"
    TEAM_INDEX = "keys:by_team"

    def __init__(self, store: Store) -> None:
        self.store = store

    async def create(
        self,
        *,
        team_id: str,
        name: str = "default",
        raw_key: str | None = None,
        rpm: int | None = None,
        tpm: int | None = None,
        hard_budget_usd: float | None = None,
    ) -> tuple[KeyRecord, str]:
        secret = raw_key or new_virtual_key()
        record = KeyRecord(
            id=new_id("key"),
            team_id=team_id,
            name=name,
            prefix=key_prefix(secret),
            key_hash=hash_api_key(secret),
            rpm=rpm,
            tpm=tpm,
            hard_budget_usd=hard_budget_usd,
        )
        await self.store.hash_set(self.HASH_INDEX, record.key_hash, record.to_json())
        await self.store.hash_set(self.ID_INDEX, record.id, record.to_json())
        existing = await self.store.hash_get(self.TEAM_INDEX, team_id)
        ids = json.loads(existing) if existing else []
        ids.append(record.id)
        await self.store.hash_set(self.TEAM_INDEX, team_id, json.dumps(ids))
        return record, secret

    async def authenticate(self, raw_key: str | None) -> Principal:
        if not raw_key:
            raise AuthError("missing API key")
        digest = hash_api_key(raw_key)
        raw = await self.store.hash_get(self.HASH_INDEX, digest)
        if raw is None:
            raise AuthError("invalid API key")
        record = KeyRecord.from_json(raw)
        if not constant_time_equals(record.key_hash, digest):
            raise AuthError("invalid API key")
        if record.disabled:
            raise ForbiddenError("API key is disabled")
        return Principal(key=record, team_id=record.team_id)

    async def get(self, key_id: str) -> KeyRecord | None:
        raw = await self.store.hash_get(self.ID_INDEX, key_id)
        return KeyRecord.from_json(raw) if raw else None

    async def list_for_team(self, team_id: str) -> list[KeyRecord]:
        raw = await self.store.hash_get(self.TEAM_INDEX, team_id)
        ids = json.loads(raw) if raw else []
        records: list[KeyRecord] = []
        for key_id in ids:
            record = await self.get(key_id)
            if record is not None:
                records.append(record)
        return records

    async def list_all(self) -> list[KeyRecord]:
        data = await self.store.hash_getall(self.ID_INDEX)
        return [KeyRecord.from_json(value) for value in data.values()]

    async def disable(self, key_id: str) -> KeyRecord:
        record = await self.get(key_id)
        if record is None:
            raise AuthError("unknown key", status_code=404, code="not_found")
        record.disabled = True
        await self.store.hash_set(self.ID_INDEX, record.id, record.to_json())
        await self.store.hash_set(self.HASH_INDEX, record.key_hash, record.to_json())
        return record

    def public_view(self, record: KeyRecord) -> dict[str, object]:
        return {
            "id": record.id,
            "team_id": record.team_id,
            "name": record.name,
            "prefix": record.prefix,
            "rpm": record.rpm,
            "tpm": record.tpm,
            "hard_budget_usd": record.hard_budget_usd,
            "disabled": record.disabled,
        }
