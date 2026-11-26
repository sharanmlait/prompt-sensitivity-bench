import os

# keep the fake local test server off any HTTP proxy
for k in ("NO_PROXY", "no_proxy"):
    os.environ[k] = ",".join(filter(None, [os.environ.get(k), "127.0.0.1", "localhost"]))
