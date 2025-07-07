#!/usr/bin/env python3
"""
main.py – minimal, production‑ready wrapper around a local Ollama instance
-------------------------------------------------------------------------

❱  POST /chat/completions
    Body : {"messages":[...]}                   (OpenAI format)
    Stream: newline delimited JSON     (tool‑calls + final answer)

❱  POST /quiz/generate
    Body : {"topic": "...", "quantity": 4, "choices": 4}
    Resp : {"quiz": {...}}                      (single JSON object)

The file is self‑contained except for rag.py (kept exactly as provided).
"""

# ───────────────────────── Imports ──────────────────────────
from __future__ import annotations

import json, math, uuid, logging, time, sys
from typing import Dict, List, Any, Generator, Callable
from http.server import BaseHTTPRequestHandler
from socketserver import ThreadingTCPServer

from pydantic import BaseModel, Field, ValidationError
import sympy
from langchain_ollama import ChatOllama
from langchain_core.messages import (
    HumanMessage, AIMessage, SystemMessage, ToolMessage, BaseMessage
)
from langchain_core.tools import tool, Tool

import rag                               # ← unmodified external module

# ─────────────────── Basic configuration ────────────────────
HOST, PORT               = "0.0.0.0", 8080
OLLAMA_BASE_URL          = "http://127.0.0.1:11434"

SMALL_MODEL              = "gemma3"   # fast “routing” model
BIG_MODEL                = "gemma3-4b-tools"   # heavy reasoning model

MAX_TOOL_DEPTH           = 5
MAX_REQUEST_SIZE_BYTES   = 1 << 20       # 1 MiB
REQUEST_TIMEOUT_SECONDS  = 60
UI_LINK                  = "/library/viewer#wikipedia_en_all_maxi_2024-01/A/" 

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s %(name)s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("OllamaWrapper")

# ────────────────────────── Pydantic I/O ────────────────────
class ChatBody(BaseModel):
    messages: List[Dict[str, Any]]

class QuizBody(BaseModel):
    topic: str
    quantity: int = Field(4, ge=1, le=20)
    choices:  int = Field(4, ge=2, le=6)

# ──────────────────────── Helper – Tools ────────────────────
SAFE_FUNCS: dict[str, Callable] = {
    "log":  math.log, "exp":  math.exp,  "sqrt": math.sqrt,
    "pow":  math.pow, "sin":  math.sin,  "cos": math.cos,
    "tan":  math.tan, "asin": math.asin, "acos": math.acos,
    "atan": math.atan,
    # convenient reciprocals
    "sec": lambda x: 1 / math.cos(x),
    "csc": lambda x: 1 / math.sin(x),
    "cot": lambda x: 1 / math.tan(x),
}

MATH_ENV = {"__builtins__": None, "math": math, **SAFE_FUNCS, "sympy": sympy}

@tool
def skip_tool() -> None:
    """Use this when any tool call is not actually needed."""
    return

@tool
def evaluate_expression(expression: str) -> str:
    """
    Evaluate mathematical expressions and calculate the result.
    Allowed functions: log(), exp(), sqrt(), pow(), sin(), cos(), tan(), and basic operators.
    """
    # recover from {"expression": "..."} or any single‑field dict
    if expression is None:
        if kwargs:                              # called as **kwargs
            if "expression" in kwargs:
                expression = kwargs["expression"]
            elif len(kwargs) == 1:               # arbitrary single field
                expression = next(iter(kwargs.values()))
                
    if not expression:                      # still nothing usable
        return json.dumps(
            {"error": "no expression supplied", "expression": ""}
        )

    try:
        sympy.sympify(expression)           # guard against injection
        res = eval(expression, MATH_ENV, {})
        return json.dumps({"result": float(res), "expression": expression})
    except Exception as e:
        return json.dumps(
            {"error": f"could not evaluate: {e}", "expression": expression}
        )

@tool
def search_wikipedia(query: str) -> str:
    """
    Search Wikipedia for information about a given topic.
    Please be more specific about the search query. Describe what you know about the topic in a sentence for more accurate result.
    Returns a summary of the content.
    """
    try:
        links = []
        out = ""
        docs = rag.rag_query(query)
        for d in docs:
            links.append({"url": UI_LINK+d['link'], "title": d['link']})
            out = f"{out}\n\nTitle: {d['link']} (score={d['score']:.3f})\n{d['text']}"

        out = f"MATERIALS={json.dumps(links)}\n{out}"
        return out or "No documents found."
    except Exception as e:
        log.error("RAG error: %s", e)
        return f"RAG retrieval failed: {e}"
    
# ───────── internal helper: call every tool safely ──────────
def _invoke_tool(tool_fn: Callable, raw) -> str:
    """
    Call a LangChain Tool or a plain python function with *raw*
    arguments coming directly from the model.
    """
    # 1) LangChain FunctionTool / StructuredTool
    if hasattr(tool_fn, "invoke"):
        # LangChain tools accept either a JSON *string* or a *dict*.
        # Pass through whatever we got – no extra guessing needed here.
        return tool_fn.invoke(raw)

    # 2) normal python function
    if isinstance(raw, dict):
        return tool_fn(**raw)
    return tool_fn(raw)

TOOLS: List[Tool] = [
    evaluate_expression, search_wikipedia, skip_tool,
]
# dict for quick manual invocation
TOOL_MAP: Dict[str, Callable] = {
    t.name: t for t in TOOLS
}

# ──────────────── Helper – Message conversion ───────────────
def oai2lc(msgs: List[Dict[str, Any]]) -> List[BaseMessage]:
    """OpenAI‑format → LangChain message objects."""
    out: List[BaseMessage] = []
    for m in msgs:
        role = m["role"]
        if role == "user":
            out.append(HumanMessage(content=str(m["content"])))
        elif role == "system":
            out.append(SystemMessage(content=str(m["content"])))
        elif role == "assistant":
            out.append(
                AIMessage(
                    content=str(m.get("content", "")),
                    tool_calls=m.get("tool_calls", []),
                    id=m.get("id"),
                )
            )
        elif role == "tool":
            out.append(
                ToolMessage(
                    content=str(m["content"]),
                    tool_call_id=m.get("tool_call_id"),
                    id=m.get("id"),
                )
            )
    return out

def lc2oai(msg: BaseMessage) -> Dict[str, Any]:
    """LangChain message object → flexible OpenAI‑like dict."""
    if isinstance(msg, HumanMessage):     role = "user"
    elif isinstance(msg, SystemMessage):  role = "system"
    elif isinstance(msg, ToolMessage):    role = "tool"
    else:                                 role = "assistant"

    payload: Dict[str, Any] = {"role": role, "content": msg.content}
    if role == "assistant" and getattr(msg, "tool_calls", None):
        payload["tool_calls"] = msg.tool_calls
    if role == "tool":
        payload["tool_call_id"] = getattr(msg, "tool_call_id", None)
    if getattr(msg, "id", None):
        payload["id"] = msg.id
    return payload

# ────────────────────────── Core Agent ──────────────────────
# ────────────────────── Core Agent (new) ─────────────────────
class OllamaAgent:
    """Encapsulates tool‑aware dialogue + quiz generation – streaming version."""

    _CLASSIFIER_PROMPT = (
        "You are a tiny routing model. Two tools are available:\n"
        " • search_wikipedia(query:str) – Retrieves factual info from Wikipedia.\n"
        " • evaluate_expression(expression:str) – Evaluates any math expression (e.g. 2^3+4*5+sqrt(16)+cos(pi/2)).\n\n"
        "Please always treat x in user's message as * "
        "Decide if the user's LAST message absolutely requires calling either "
        "tool in order to produce a complete and correct answer.\n"
        "Answer with one word ONLY: YES / NO – NO OTHER TEXT."
    )

    def __init__(self) -> None:
        self.classifier_llm = ChatOllama(
            model=SMALL_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0
        )
        self.big_llm_plain = ChatOllama(
            model=BIG_MODEL,
            base_url=OLLAMA_BASE_URL,
        )
        self.big_llm_tools = self.big_llm_plain.bind_tools(TOOLS)

    # ───────────────────────── helpers ──────────────────────
    def _needs_tool(self, lc_msgs: List[BaseMessage]) -> bool:
        if not lc_msgs:
            return False
        last_user = next((m for m in reversed(lc_msgs) if isinstance(m, HumanMessage)), None)
        if last_user is None:
            return False
        try:
            reply: AIMessage = self.classifier_llm.invoke([
                SystemMessage(content=self._CLASSIFIER_PROMPT),
                last_user,
            ])
            return reply.content.strip().upper().startswith("Y")
        except Exception as e:
            log.warning("tool‑needed classification failed – fallback YES (%s)", e)
            return True

    # ────────────────── single‑pass chat pipeline ───────────
    def stream_chat(
        self,
        messages: List[Dict[str, Any]],
    ) -> Generator[Dict[str, Any], None, None]:
        """
        0. convert incoming msgs
        1. classifier decides tool requirement
        2. (optional) single tool call generation
        3. execute tool + emit the result
        4. FINAL ANSWER – streamed token by token (=> no more tool calls)
        """
        lc_msgs: List[BaseMessage] = oai2lc(messages)

        # 1) decide if we need any tool at all
        need_tool = self._needs_tool(lc_msgs)
        log.info("Need‑tool classifier decision: %s", need_tool)

        # if not need_tool:
            # a tiny guardrail for cases where the 8‑B model still tries a tool
            # lc_msgs.insert(
            #     0,
                # SystemMessage(
                #     content="The router decided NO external tools are required. "
                #             "Answer directly; if unsure, call `skip_tool`."
                # )
            # )

        # 2) if a tool is required, ask the model (single call only)
        if need_tool:
            ai_call: AIMessage = self.big_llm_tools.invoke(lc_msgs)
            if not getattr(ai_call, "id", None):
                ai_call.id = str(uuid.uuid4())
            lc_msgs.append(ai_call)
            yield lc2oai(ai_call)                   # → stream tool‑call line

            if len(ai_call.tool_calls) >= 1:
                call = ai_call.tool_calls[0]            # single‑tool policy
                call.setdefault("id", str(uuid.uuid4()))
                name = call["name"]

                # recover arguments (json or raw string)
                raw = call.get("arguments") or call.get("args") or {}
                if isinstance(raw, str):
                    try:
                        raw = json.loads(raw)
                    except Exception:
                        pass
                if isinstance(raw, dict) and not raw:
                    raw = call.get("arguments") or call.get("args") or ""

                # 3) execute the tool safely
                try:
                    tool_fn = TOOL_MAP[name]
                    result = _invoke_tool(tool_fn, raw)
                except Exception as e:
                    log.exception("Tool %s failed", name)
                    result = f"[tool error: {e}]"

                tool_msg = ToolMessage(
                    content=str(result),
                    tool_call_id=call["id"],
                )
                # lc_msgs.append(tool_msg)
                # Add a SystemMessage of the query and result to the list of messages
                lc_msgs.append(SystemMessage(content=f"AUTO-GENERATED MESSAGE: Here are some additional information, use it to assist you in answering the user's question: {result}"))
                yield lc2oai(tool_msg)                  # → stream tool‑result line

        # 4) final assistant answer – **pure** model, streaming chunks
        #    (no more tool binding, no loop, no second detection)
        print(lc_msgs)
        for chunk in self.big_llm_plain.stream(lc_msgs):
            # chunk is an AIMessageChunk → emit only the delta text
            if not chunk.content:
                continue
            yield {"role": "assistant", "delta": chunk.content}

# ──────────────────────── HTTP machinery ─────────────────────
class Handler(BaseHTTPRequestHandler):
    agent = OllamaAgent()      # shared singleton

    # utility – chunked transfer so we can stream indefinitely
    def _init_stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def _write_chunk(self, s: str):
        if not s.endswith("\n"):
            s += "\n"
        data = s.encode("utf-8")
        self.wfile.write(f"{len(data):X}\r\n".encode("ascii") + data + b"\r\n")
        self.wfile.flush()

    def _finish_stream(self):
        self.wfile.write(b"0\r\n\r\n")

    # safety – cap request body size
    def _read_json(self, limit=MAX_REQUEST_SIZE_BYTES) -> Any:
        length = int(self.headers.get("Content-Length", "0"))
        if length > limit:
            raise ValueError("payload too large")
        raw = self.rfile.read(length) if length else b""
        return json.loads(raw or "{}")

    # ───────────────────── POST endpoints ────────────────────
    def do_POST(self):
        try:
            if self.path == "/chat/completions":
                self._chat_endpoint()
            elif self.path == "/quiz/generate":
                self._quiz_endpoint()
            else:
                self._send_json(404, {"error": "endpoint not found"})
        except Exception as e:
            log.exception("Request failed")
            self._send_json(500, {"error": "internal server error", "details": str(e)})

    # ────────────── /chat/completions endpoint (new) ─────────────
    def _chat_endpoint(self):
        try:
            body = ChatBody.model_validate(self._read_json())
        except ValidationError as e:
            return self._send_json(400, {"error": "invalid body", "details": e.errors()})

        self._init_stream()
        start = time.time()
        for piece in self.agent.stream_chat(body.messages):
            if time.time() - start > REQUEST_TIMEOUT_SECONDS:
                self._write_chunk(json.dumps({"error": "timeout"}))
                break
            # every *piece* is already a small JSON‑serialisable dict
            self._write_chunk(json.dumps(piece, ensure_ascii=False))
        self._finish_stream()

    # ───────────────── endpoint: /quiz/generate ───────────────
    def _quiz_endpoint(self):
        try:
            body = QuizBody.model_validate(self._read_json())
        except ValidationError as e:
            return self._send_json(400, {"error": "invalid body", "details": e.errors()})

        quiz = self.agent.generate_quiz(body.topic, body.quantity, body.choices)
        self._send_json(200, {"quiz": quiz})

    # ─────────────────── small helpers ────────────────────────
    def _send_json(self, code: int, payload: Any):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    # silence noisy logs
    def log_message(self, fmt, *args):  # noqa: N802
        log.debug("%s - " + fmt, self.client_address[0], *args)

# ────────────────────────── Entrypoint ───────────────────────
def main():
    with ThreadingTCPServer((HOST, PORT), Handler) as httpd:
        log.info("⇢  HTTP server listening on %s:%s", HOST, PORT)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            log.info("KeyboardInterrupt  → shutting down")
        finally:
            httpd.server_close()

if __name__ == "__main__":
    # print(evaluate_expression.invoke("10*10/sqrt(10)"))
    if sys.version_info < (3, 10):
        sys.exit("Python ≥ 3.10 required.")
    main()