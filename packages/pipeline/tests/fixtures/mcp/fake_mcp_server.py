"""A tiny stdio JSON-RPC fake of vanilla @playwright/mcp (offline).

Speaks just enough of the MCP wire protocol (newline-delimited JSON-RPC 2.0)
to prove the fetcher's spawn/wire path without Node.js, a browser engine or the
network: ``initialize`` -> ``notifications/initialized`` -> ``tools/list`` ->
``tools/call``. It answers the three tools the fetcher uses with deterministic
content driven by the URL, in the REAL upstream text shapes:

* ``browser_navigate`` — ``### Page`` + ``- Page URL:`` and an ``- HTTP status:``
  line ONLY for non-2xx (vanilla reports no status for 2xx).
* ``browser_network_requests`` — ``### Result`` with
  ``1. [GET] <url> => [<status>] <reason>`` (the document status source).
* ``browser_evaluate`` — a JSON-quoted HTML string under ``### Result``.
* ``browser_snapshot`` — an accessibility tree under ``### Snapshot``.
"""

from __future__ import annotations

import json
import os
import sys

PROTOCOL_VERSION = "2025-06-18"

TOOLS = [
    {
        "name": "browser_navigate",
        "inputSchema": {"type": "object", "properties": {"url": {"type": "string"}}},
    },
    {
        "name": "browser_network_requests",
        "inputSchema": {
            "type": "object",
            "properties": {
                "static": {"type": "boolean", "default": False},
                "filter": {"type": "string"},
                "all": {"type": "boolean"},
                "filename": {"type": "string"},
            },
        },
    },
    {
        "name": "browser_evaluate",
        "inputSchema": {"type": "object", "properties": {"function": {"type": "string"}}},
    },
    {
        "name": "browser_snapshot",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {"name": "browser_close", "inputSchema": {"type": "object", "properties": {}}},
]


def page_for(url: str) -> str:
    return f"<html><body><p>fake page for {url}</p></body></html>"


def handle_call(name: str, arguments: dict) -> dict:
    if name == "browser_navigate":
        url = str(arguments.get("url") or "")
        # PLAYWRIGHT_MCP_-prefixed so the fetcher's passthrough forwards it:
        # set PLAYWRIGHT_MCP_FAKE_NAV_ERROR to make navigation fail over the
        # actual stdio wire with the vanilla ### Error shape.
        error = os.environ.get("PLAYWRIGHT_MCP_FAKE_NAV_ERROR", "").strip()
        if error:
            return {
                "isError": True,
                "text": f"### Error\n{error}",
            }
        status = 404 if url.rstrip("/").endswith("/missing") else 200
        LAST_URL["value"] = url
        lines = [
            "### Ran Playwright code",
            "```js",
            f"await page.goto('{url}');",
            "```",
            "",
            "### Page",
            f"- Page URL: {url}",
        ]
        if status < 200 or status >= 300:
            lines.append(f"- HTTP status: {status} Not Found")
        lines += ["", "### Snapshot", "- generic [ref=e1]: fake"]
        return {"text": "\n".join(lines)}
    if name == "browser_network_requests":
        url = LAST_URL["value"]
        status = 404 if url.rstrip("/").endswith("/missing") else 200
        reason = "Not Found" if status == 404 else "OK"
        # Upstream network.ts renderRequestLine, in the ### Result section.
        # static=true is required for a successful document to be listed.
        return {"text": f"### Result\n1. [GET] {url} => [{status}] {reason}"}
    if name == "browser_evaluate":
        function = str(arguments.get("function") or "")
        if "outerHTML" not in function:
            return {"isError": True, "text": "### Error\nunsupported evaluate function"}
        html = page_for(LAST_URL["value"])
        return {
            "text": (
                f"### Result\n{json.dumps(html)}\n\n"
                "### Ran Playwright code\n```js\n"
                "await page.evaluate(() => document.documentElement.outerHTML);\n```"
            )
        }
    if name == "browser_snapshot":
        return {"text": "### Snapshot\n- generic [ref=e1]: fake page"}
    if name == "browser_close":
        return {"text": ""}
    return {"isError": True, "text": f"### Error\nunknown tool {name}"}


LAST_URL = {"value": ""}


def reply(request_id, result=None, error=None) -> dict:
    message: dict = {"jsonrpc": "2.0", "id": request_id}
    if error is not None:
        message["error"] = error
    else:
        message["result"] = result
    return message


def serve() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        method = message.get("method", "")
        request_id = message.get("id")
        if request_id is None:
            # A notification (e.g. notifications/initialized): no reply.
            continue
        if method == "initialize":
            params = message.get("params") or {}
            sys.stdout.write(
                json.dumps(
                    reply(
                        request_id,
                        {
                            "protocolVersion": params.get("protocolVersion", PROTOCOL_VERSION),
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "fake-playwright-mcp", "version": "0"},
                        },
                    )
                )
                + "\n"
            )
        elif method == "tools/list":
            sys.stdout.write(json.dumps(reply(request_id, {"tools": TOOLS})) + "\n")
        elif method == "tools/call":
            params = message.get("params") or {}
            answer = handle_call(str(params.get("name")), dict(params.get("arguments") or {}))
            result = {
                "content": [{"type": "text", "text": str(answer.get("text", ""))}],
                "isError": bool(answer.get("isError", False)),
            }
            if "structuredContent" in answer:
                result["structuredContent"] = answer["structuredContent"]
            sys.stdout.write(json.dumps(reply(request_id, result)) + "\n")
        else:
            sys.stdout.write(
                json.dumps(
                    reply(
                        request_id,
                        error={"code": -32601, "message": f"method not found: {method}"},
                    )
                )
                + "\n"
            )
        sys.stdout.flush()


if __name__ == "__main__":
    serve()
