"""The TypeScript vault MCP server for the agentic_search and agentic_vault arms,
and the checks that a run talks to the server it started.

With a fixed port, a server left over from a killed run (or any other process on
that port) could answer instead, and the agent would get its tools and its vault
without a trace of it in the results. So the server gets a free port, and nothing
starts if something already answers there. Its stderr is kept and shown if it
exits before it is ready. Its /health must echo a random instance token given at
start, report the vault's note count and offer exactly the tools asked for, and
the tool list the client then receives is checked once more. With
--exit-with-stdin the server stops when its stdin closes, which happens when this
process dies, so a killed run does not leave it listening.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import socket
import subprocess
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import IO
from urllib.request import urlopen

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from lrr.corpus import ROOT

SERVER = ROOT / "mcp-vault" / "src" / "server.ts"
# The server's TOOL_NAMES (mcp-vault/src/tools.ts), all of which it offers by default.
VAULT_TOOLS = ("search_notes", "read_note", "get_links", "get_backlinks", "list_notes",
               "query_frontmatter", "vault_overview")
START_TIMEOUT_S = 10.0
POLL_S = 0.1
SHOWN_STDERR = 2000  # characters of the server's stderr put into an error


@dataclass(frozen=True)
class Expected:
    notes: int
    tools: tuple[str, ...]
    instance: str


def requested(tools: str) -> tuple[str, ...]:
    return tuple(t.strip() for t in tools.split(",") if t.strip()) or VAULT_TOOLS


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def answers(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(1)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def server_command(vault: str, port: int, tools: str, instance: str) -> list[str]:
    command = ["node", str(SERVER), "--vault", vault, "--http", str(port),
               "--instance", instance, "--exit-with-stdin"]
    return [*command, "--tools", tools] if tools else command


def launch(vault: str, port: int, tools: str,
           instance: str) -> tuple[subprocess.Popen[bytes], IO[bytes]]:
    """Start the server with its stderr in a file, so a failed start can be explained."""
    log = tempfile.TemporaryFile()  # noqa: SIM115 - outlives this call; stop() closes it
    try:
        process = subprocess.Popen(server_command(vault, port, tools, instance),
                                   stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log)
    except BaseException:
        log.close()
        raise
    return process, log


def stderr_of(log: IO[bytes]) -> str:
    log.seek(0)
    text = log.read().decode(errors="replace").strip()
    return text[-SHOWN_STDERR:] or "(nothing on stderr)"


def health(port: int) -> dict | None:
    """The /health body, or None while nothing answers yet."""
    try:
        with urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as response:
            raw = response.read()
    except OSError:
        return None
    try:
        return json.loads(raw)
    except ValueError as error:
        raise RuntimeError(f"port {port} answered /health with something that is not "
                           f"JSON: {raw[:200]!r}") from error


def check(body: dict, expected: Expected, port: int) -> None:
    if body.get("instance") != expected.instance:
        raise RuntimeError(f"the server on port {port} is not the server this run started "
                           f"(instance {body.get('instance')!r}, expected {expected.instance!r})")
    offered = sorted(body.get("tools") or [])
    if offered != sorted(expected.tools):
        raise RuntimeError(f"the server on port {port} offers tools {offered} but "
                           f"{sorted(expected.tools)} were asked for")
    if body.get("notes") != expected.notes:
        raise RuntimeError(f"the server on port {port} serves {body.get('notes')} notes but "
                           f"the vault has {expected.notes}")


async def wait_until_ready(process: subprocess.Popen[bytes], log: IO[bytes], port: int,
                           expected: Expected) -> dict:
    """Poll /health until the server started here answers, and check what it serves."""
    for _ in range(round(START_TIMEOUT_S / POLL_S)):
        code = process.poll()
        if code is not None:
            raise RuntimeError(f"the vault MCP server exited with code {code} before it "
                               f"answered on port {port}:\n{stderr_of(log)}")
        body = await asyncio.to_thread(health, port)
        if body is not None:
            check(body, expected, port)
            return body
        await asyncio.sleep(POLL_S)
    raise RuntimeError(f"the vault MCP server did not answer on port {port} within "
                       f"{START_TIMEOUT_S:.0f} s:\n{stderr_of(log)}")


def stop(process: subprocess.Popen[bytes], log: IO[bytes]) -> None:
    if process.stdin is not None:
        process.stdin.close()
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)
    log.close()


@asynccontextmanager
async def vault_server(vault: str, notes: int, tools: str = "",
                       port: int = 0) -> AsyncIterator[list[BaseTool]]:
    """Start the server on `port` (a free one if 0) and yield its tools, once it has
    shown that it is the server started here, on this vault, with these tools."""
    port = port or free_port()
    if answers(port):
        raise RuntimeError(f"something already answers on port {port}; the vault MCP server "
                           "is not started there")
    expected = Expected(notes, requested(tools), secrets.token_hex(8))
    process, log = launch(vault, port, tools, expected.instance)
    try:
        await wait_until_ready(process, log, port, expected)
        client = MultiServerMCPClient({"vault": {"transport": "streamable_http",
                                                 "url": f"http://127.0.0.1:{port}/mcp"}})
        found = await client.get_tools()
        names = sorted(t.name for t in found)
        if names != sorted(expected.tools):
            raise RuntimeError(f"the MCP client got tools {names} but {sorted(expected.tools)} "
                               "were asked for")
        yield found
    finally:
        stop(process, log)
