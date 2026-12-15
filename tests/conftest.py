"""Společné nastavení testů."""

import os

# Starlette TestClient posílá hlavičku ``Host: testserver`` — povolit ji ochraně proti DNS rebindingu
_hosts = {h for h in os.environ.get("FINDEX_ALLOWED_HOSTS", "").split(",") if h.strip()}
_hosts.add("testserver")
os.environ["FINDEX_ALLOWED_HOSTS"] = ",".join(sorted(_hosts))
