import asyncio
import json
import shutil
import socket
import sys

import pytest

from lrr.arms import vault_mcp

ALL = vault_mcp.VAULT_TOOLS
needs_server = pytest.mark.skipif(
    shutil.which("node") is None
    or not (vault_mcp.SERVER.parents[1] / "node_modules").exists(),
    reason="needs node, and `npm ci` run in mcp-vault, to run the real server")

# Serves /health with the body given on its command line. "echo" puts the instance
# token it was started with into the body, as the real server does; anything else
# is reported as the instance, as a different server would.
FAKE = """
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
port, instance, body = int(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3])
token = sys.argv[4] if instance == "echo" else instance

class Health(BaseHTTPRequestHandler):
    def do_GET(self):
        data = json.dumps({**body, "instance": token}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass

HTTPServer(("127.0.0.1", port), Health).serve_forever()
"""


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """Make vault_server start the fake instead of node, with a chosen /health body."""
    script = tmp_path / "fake_server.py"
    script.write_text(FAKE)
    started: list[list[str]] = []

    def install(body: dict, instance: str = "echo") -> list[list[str]]:
        def command(_vault, port, _tools, token):
            cmd = [sys.executable, str(script), str(port), instance, json.dumps(body), token]
            started.append(cmd)
            return cmd
        monkeypatch.setattr(vault_mcp, "server_command", command)
        return started

    return install


async def tool_names(vault: str, notes: int, tools: str = "", port: int = 0) -> list[str]:
    async with vault_mcp.vault_server(vault, notes, tools, port) as found:
        return sorted(t.name for t in found)


def start(vault: str, notes: int, tools: str = "", port: int = 0) -> list[str]:
    return asyncio.run(tool_names(vault, notes, tools, port))


def test_a_server_that_exits_at_once_fails_loudly_with_its_stderr(monkeypatch):
    monkeypatch.setattr(vault_mcp, "server_command", lambda *_: [
        sys.executable, "-c",
        "import sys; sys.stderr.write('Error: listen EADDRINUSE 127.0.0.1\\n'); sys.exit(3)"])
    with pytest.raises(RuntimeError, match=r"(?s)exited with code 3 before it answered.*"
                                           r"Error: listen EADDRINUSE 127\.0\.0\.1"):
        start("vault", 4)


def test_a_port_that_already_answers_is_refused_before_anything_starts(fake):
    started = fake({"notes": 4, "tools": ALL})
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        with pytest.raises(RuntimeError, match=f"something already answers on port {port}"):
            start("vault", 4, port=port)
    assert started == []


def test_a_server_offering_other_tools_is_refused(fake):
    fake({"notes": 4, "tools": ["search_notes", "read_note"]})
    with pytest.raises(RuntimeError, match=r"offers tools \['read_note', 'search_notes'\] but "
                                           r"\['get_backlinks', 'get_links', 'list_notes', "
                                           r"'query_frontmatter', 'read_note', 'search_notes', "
                                           r"'vault_overview'\] were asked for"):
        start("vault", 4)


def test_a_server_with_another_vault_is_refused(fake):
    fake({"notes": 395, "tools": ["search_notes", "read_note"]})
    with pytest.raises(RuntimeError, match="serves 395 notes but the vault has 4"):
        start("vault", 4, "search_notes,read_note")


def test_a_server_that_is_not_the_one_started_is_refused(fake):
    fake({"notes": 4, "tools": ALL}, instance="someone-else")
    with pytest.raises(RuntimeError, match="is not the server this run started"):
        start("vault", 4)


def test_ready_returns_the_health_of_the_server_it_started(fake):
    fake({"notes": 4, "tools": ["read_note", "search_notes"]})

    async def ready() -> dict:
        port = vault_mcp.free_port()
        token = "abc123"
        process, log = vault_mcp.launch("vault", port, "search_notes,read_note", token)
        try:
            return await vault_mcp.wait_until_ready(
                process, log, port, vault_mcp.Expected(4, ("search_notes", "read_note"), token))
        finally:
            process.terminate()
            process.wait(timeout=10)

    assert asyncio.run(ready()) == {"notes": 4, "tools": ["read_note", "search_notes"],
                                    "instance": "abc123"}


@needs_server
def test_the_real_server_on_the_toy_vault_offers_exactly_the_tools_asked_for(bench):
    root = str(bench.index.vault.root)
    notes = len(bench.index.vault.notes)
    assert notes == 4
    assert start(root, notes, "search_notes,read_note") == ["read_note", "search_notes"]
    assert start(root, notes) == sorted(ALL)


@needs_server
def test_the_real_server_on_a_taken_port_says_why_it_stopped(bench):
    async def clash(port: int) -> None:
        process, log = vault_mcp.launch(str(bench.index.vault.root), port, "", "t")
        try:
            await vault_mcp.wait_until_ready(process, log, port, vault_mcp.Expected(4, ALL, "t"))
        finally:
            vault_mcp.stop(process, log)

    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        with pytest.raises(RuntimeError, match=f"(?s)exited with code 1.*cannot listen on "
                                               f"127.0.0.1:{port}: EADDRINUSE"):
            asyncio.run(clash(port))


@needs_server
def test_the_real_server_exits_when_the_process_that_started_it_goes(bench):
    port = vault_mcp.free_port()
    process, log = vault_mcp.launch(str(bench.index.vault.root), port, "", "t")
    try:
        body = asyncio.run(vault_mcp.wait_until_ready(process, log, port,
                                                      vault_mcp.Expected(4, ALL, "t")))
        assert body["instance"] == "t"
        assert process.stdin is not None
        process.stdin.close()  # what the parent's death does to the pipe
        assert process.wait(timeout=10) == 0
    finally:
        vault_mcp.stop(process, log)
