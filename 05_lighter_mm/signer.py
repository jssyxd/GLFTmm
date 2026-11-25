"""Order signing / submission boundary.

Two implementations:

  DryRunSigner      default, no credentials, records what it *would* have sent.
                    Used for verification and for paper runs.

  LighterSdkSigner  thin wrapper over the official Python SDK (`lighter-sdk`).
                    UNVERIFIED LIVE PATH: the SDK's surface changes between
                    versions and this repo was authored without an API key, so
                    every method here is written against the documented shape
                    (`SignerClient.create_order/cancel_order/cancel_all_orders`)
                    and fails loudly with `describe()` output if the installed
                    version differs.

Why the split matters: the strategy loop must be testable without a key, and a
signing failure must never be silently swallowed into "no order" (that is exactly
how the inherited SNDK deployment ran for hours with a dead toxicity gate).

Environment (only for --live):
  LIGHTER_ACCOUNT_INDEX, LIGHTER_API_PRIVATE_KEY, LIGHTER_API_KEY_INDEX
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field

log = logging.getLogger("lighter.signer")


@dataclass
class Order:
    market_id: int
    symbol: str
    side: str                 # "buy" | "sell"
    price: float
    size: float
    client_id: int
    order_id: str = ""
    placed_ms: int = 0
    cancel_at_ms: int | None = None
    meta: dict = field(default_factory=dict)


class Signer:
    venue: str = ""
    mode: str = "dry"

    def place(self, order: Order) -> Order:
        raise NotImplementedError

    def cancel(self, order: Order) -> None:
        raise NotImplementedError

    def cancel_all(self, market_id: int | None = None) -> None:
        raise NotImplementedError

    def presign_cancel_all(self, market_id: int) -> None:
        """Optional optimisation: cache a signed cancel-all so the reaction to an
        external impulse does not pay signing latency. No-op where unsupported."""
        return None


class DryRunSigner(Signer):
    def __init__(self, venue: str):
        self.venue = venue
        self.mode = "dry"
        self.sent: list[Order] = []
        self._n = 0

    def place(self, order: Order) -> Order:
        self._n += 1
        order.order_id = f"dry-{self._n}"
        order.placed_ms = int(time.time() * 1000)
        self.sent.append(order)
        return order

    def cancel(self, order: Order) -> None:
        log.debug("dry cancel %s %s @ %s", order.symbol, order.side, order.price)

    def cancel_all(self, market_id: int | None = None) -> None:
        log.debug("dry cancel_all market=%s", market_id)


class LighterSdkSigner(Signer):
    """Requires: uv add lighter-sdk (import name: lighter)."""

    def __init__(self, venue: str, rest_base: str):
        self.venue = venue
        self.mode = "live"
        self.rest_base = rest_base
        try:
            import lighter  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                "lighter-sdk not installed. `uv add lighter-sdk` then re-run with --live. "
                "Dry-run needs no SDK."
            ) from e
        import lighter

        self.sdk = lighter
        self.account_index = int(os.environ["LIGHTER_ACCOUNT_INDEX"])
        self.api_key_index = int(os.environ.get("LIGHTER_API_KEY_INDEX", "0"))
        self.private_key = os.environ["LIGHTER_API_PRIVATE_KEY"]
        client_cls = getattr(lighter, "SignerClient", None)
        if client_cls is None:
            raise RuntimeError(f"SignerClient missing; SDK exposes: {self.describe()}")
        try:
            self.client = client_cls(self.rest_base, self.private_key, self.account_index, self.api_key_index)
        except TypeError:
            # older signature: (url, account_index, api_private_key, api_key_index)
            self.client = client_cls(self.rest_base, self.account_index, self.private_key, self.api_key_index)

    def describe(self) -> list[str]:
        return [n for n in dir(self.sdk) if not n.startswith("_")][:80]

    def place(self, order: Order) -> Order:
        fn = getattr(self.client, "create_order", None) or getattr(self.client, "order", None)
        if fn is None:
            raise RuntimeError(f"no create_order on SignerClient; has {[m for m in dir(self.client) if not m.startswith('_')][:60]}")
        is_ask = order.side == "sell"
        # maker-only: post_only / time_in_force must be set by the SDK call; the
        # exact kwargs differ per version, so try the documented set and report.
        attempts = [
            dict(market_index=order.market_id, client_order_index=order.client_id,
                 base_amount=order.size, price=order.price, is_ask=is_ask,
                 order_type=self.sdk.ORDER_TYPE_LIMIT,
                 time_in_force=self.sdk.ORDER_TIME_IN_FORCE_POST_ONLY,
                 reduce_only=False, trigger_price=0.0),
            dict(market_index=order.market_id, client_order_index=order.client_id,
                 base_amount=int(order.size * 10 ** 6), price=int(order.price * 10 ** 4),
                 is_ask=is_ask, order_type=0, time_in_force=1, reduce_only=False),
        ]
        last = None
        for kw in attempts:
            try:
                tx, tx_hash, err = fn(**kw)
                if err:
                    raise RuntimeError(f"exchange rejected: {err}")
                order.order_id = str(tx_hash)
                order.placed_ms = int(time.time() * 1000)
                return order
            except TypeError as e:
                last = e
                continue
            except Exception as e:
                raise RuntimeError(f"place failed: {e}") from e
        raise RuntimeError(f"SDK signature mismatch, adapt signer.py: {last}")

    def cancel(self, order: Order) -> None:
        fn = getattr(self.client, "cancel_order", None)
        if fn is None:
            raise RuntimeError("no cancel_order on SignerClient")
        try:
            fn(market_index=order.market_id, order_index=int(order.order_id))
        except TypeError:
            fn(order.market_id, order.order_id)

    def cancel_all(self, market_id: int | None = None) -> None:
        fn = getattr(self.client, "cancel_all_orders", None)
        if fn is None:
            raise RuntimeError("no cancel_all_orders on SignerClient")
        if market_id is not None:
            fn(market_index=market_id)
        else:
            fn()


def build_signer(venue: str, rest_base: str, live: bool) -> Signer:
    if not live:
        return DryRunSigner(venue)
    missing = [k for k in ("LIGHTER_ACCOUNT_INDEX", "LIGHTER_API_PRIVATE_KEY") if not os.environ.get(k)]
    if missing:
        raise RuntimeError(f"--live requires env {missing}")
    return LighterSdkSigner(venue, rest_base)
