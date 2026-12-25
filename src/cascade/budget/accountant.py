"""Pre-flight reservation and post-flight reconciliation of team spend."""

from __future__ import annotations

from dataclasses import dataclass

from cascade.errors import BudgetExceededError
from cascade.store.base import BudgetSnapshot, Store

MICRO_PER_USD = 1_000_000


def usd_to_micro(amount: float) -> int:
    return round(amount * MICRO_PER_USD)


def micro_to_usd(amount: int) -> float:
    return amount / MICRO_PER_USD


@dataclass(frozen=True)
class Reservation:
    team_id: str
    key_id: str
    reserved_micro: int
    soft_limit_micro: int
    hard_limit_micro: int


@dataclass(frozen=True)
class Reconciliation:
    actual_micro: int
    reserved_micro: int
    snapshot: BudgetSnapshot
    crossed_soft_budget: bool
    saved_micro: int = 0


class BudgetAccountant:
    def __init__(self, store: Store) -> None:
        self.store = store

    def _team_key(self, team_id: str) -> str:
        return f"team:{team_id}"

    def _key_key(self, key_id: str) -> str:
        return f"vkey:{key_id}"

    async def reserve(
        self,
        *,
        team_id: str,
        key_id: str,
        amount_micro: int,
        hard_limit_usd: float,
        soft_limit_usd: float,
        key_hard_limit_usd: float | None = None,
    ) -> Reservation:
        amount = max(0, amount_micro)
        hard = usd_to_micro(hard_limit_usd)
        result = await self.store.budget_reserve(self._team_key(team_id), amount, hard)
        if not result.allowed:
            raise BudgetExceededError(
                "team hard budget exceeded",
                extra={
                    "team_id": team_id,
                    "spent_usd": micro_to_usd(result.snapshot.spent_micro),
                    "reserved_usd": micro_to_usd(result.snapshot.reserved_micro),
                    "hard_budget_usd": hard_limit_usd,
                },
            )
        if key_hard_limit_usd is not None:
            key_hard = usd_to_micro(key_hard_limit_usd)
            key_result = await self.store.budget_reserve(self._key_key(key_id), amount, key_hard)
            if not key_result.allowed:
                await self.store.budget_reconcile(self._team_key(team_id), amount, 0)
                raise BudgetExceededError(
                    "virtual key hard budget exceeded",
                    extra={"key_id": key_id, "hard_budget_usd": key_hard_limit_usd},
                )
        return Reservation(
            team_id=team_id,
            key_id=key_id,
            reserved_micro=amount,
            soft_limit_micro=usd_to_micro(soft_limit_usd),
            hard_limit_micro=hard,
        )

    async def reconcile(
        self,
        reservation: Reservation,
        actual_micro: int,
        *,
        key_hard_limit_usd: float | None = None,
    ) -> Reconciliation:
        actual = max(0, actual_micro)
        before = await self.store.budget_get(self._team_key(reservation.team_id), reservation.hard_limit_micro)
        snapshot = await self.store.budget_reconcile(
            self._team_key(reservation.team_id),
            reservation.reserved_micro,
            actual,
        )
        if key_hard_limit_usd is not None:
            await self.store.budget_reconcile(
                self._key_key(reservation.key_id),
                reservation.reserved_micro,
                actual,
            )
        crossed = before.spent_micro < reservation.soft_limit_micro <= snapshot.spent_micro or (
            before.spent_micro < reservation.soft_limit_micro and snapshot.spent_micro >= reservation.soft_limit_micro
        )
        return Reconciliation(
            actual_micro=actual,
            reserved_micro=reservation.reserved_micro,
            snapshot=snapshot,
            crossed_soft_budget=crossed,
            saved_micro=max(0, reservation.reserved_micro - actual),
        )

    async def release(self, reservation: Reservation, *, key_budget: bool = False) -> BudgetSnapshot:
        snapshot = await self.store.budget_reconcile(
            self._team_key(reservation.team_id),
            reservation.reserved_micro,
            0,
        )
        if key_budget:
            await self.store.budget_reconcile(
                self._key_key(reservation.key_id),
                reservation.reserved_micro,
                0,
            )
        return snapshot

    async def snapshot(self, team_id: str, hard_limit_usd: float) -> BudgetSnapshot:
        return await self.store.budget_get(self._team_key(team_id), usd_to_micro(hard_limit_usd))
