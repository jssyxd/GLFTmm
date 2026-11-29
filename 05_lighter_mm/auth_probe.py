import asyncio
import json
import os
import sys
import urllib.request

sys.path.insert(0, "/opt/lighter-mm/05_lighter_mm")
import lighter
from lighter_client import VENUES


async def main() -> int:
    base = VENUES["rh"]["rest"]
    acc = int(os.environ["LIGHTER_ACCOUNT_INDEX"])
    c = lighter.SignerClient(base, acc, {int(os.environ["LIGHTER_API_KEY_INDEX"]): os.environ["LIGHTER_API_PRIVATE_KEY"]})
    auth, err = c.create_auth_token_with_expiry()
    print("token err=", err, "len=", len(auth or ""))

    def get(url, headers=None):
        req = urllib.request.Request(url, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=8) as r:
                return r.status, r.read()[:400].decode("utf-8", "replace")
        except Exception as e:
            body = getattr(e, "read", lambda: b"")()[:200]
            return getattr(e, "code", "ERR"), f"{e} | {body!r}"

    print("A acct+auth query:", get(f"{base}/api/v1/account?by=index&value={acc}&auth={auth}"))
    print("B acct header:", get(f"{base}/api/v1/account?by=index&value={acc}", {"Authorization": auth}))
    print("C active orders query:", get(f"{base}/api/v1/accountActiveOrders?account_index={acc}&market_id=25&auth={auth}"))
    print("D active orders header:", get(f"{base}/api/v1/accountActiveOrders?account_index={acc}&market_id=25", {"Authorization": auth}))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
