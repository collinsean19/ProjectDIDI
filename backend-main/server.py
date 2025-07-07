from http.server import BaseHTTPRequestHandler, HTTPServer
import time
from main import sendMessage
from urllib.parse import urlparse, parse_qs
from agent import generate_quiz
import json

hostName = "0.0.0.0"
serverPort = 8080

# converted message in format
# {"role": "system", "content": {"type": "text", "text": "Hello, how can I help you today?"}}


from langchain_core.messages.human import HumanMessage
from langchain_core.messages.ai import AIMessage
from langchain_core.messages.tool import ToolMessage
from langchain_core.messages.system import SystemMessage
def convert_message(message):
    if isinstance(message, HumanMessage):
        return {"role": "user", "content": message.content, "id": message.id}
    if isinstance(message, AIMessage):
        if message.tool_calls:
            return {"role": "assistant", "content": message.content, "id": message.id, "tool_calls": message.tool_calls}
        else:
            return {"role": "assistant", "content": message.content, "id": message.id}
    if isinstance(message, SystemMessage):
        return {"role": "system", "content": message.content, "id": message.id}
    if isinstance(message, ToolMessage):
        if message.tool_call_id:
            return {"role": "tool", "content": message.content, "id": message.id, "tool_call_id": message.tool_call_id}
        else:
            return {"role": "tool", "content": message.content, "id": message.id}
    if message.role == "user":
        return {"role": "user", "content": message.content, "id": message.id}
    if message.role == "assistant":
        if message.tool_calls:
            return {"role": "assistant", "content": message.content, "id": message.id, "tool_calls": message.tool_calls}
        else:
            return {"role": "assistant", "content": message.content, "id": message.id}
    if message.role == "system":
        return {"role": "system", "content": message.content, "id": message.id}
    if message.role == "tool":
        if message.tool_call_id:
            return {"role": "tool", "content": message.content, "id": message.id, "tool_call_id": message.tool_call_id}
        else:
            return {"role": "tool", "content": message.content, "id": message.id}
    
print("Loading server...")

class MyServer(BaseHTTPRequestHandler):
    # def do_GET(self):
    #     params = parse_qs(urlparse(self.path).query)
    #     self.handle_request(params)

    def do_POST(self):
        content_length = int(self.headers.get('Content-Length', 0))
        post_data = self.rfile.read(content_length)
        params = json.loads(post_data) if post_data else {}
        self.handle_request(params)

    def handle_request(self, params):
        self.send_response(200)
        self.send_header('Content-type', 'application/json')
        self.end_headers()
        
        if self.path == "/chat/completions":
            delta_messages = sendMessage(params.get('id', ''), params.get('messages', ''))
            flag_skip = False
            print(params.get('messages', ''))
            for it in delta_messages:
                # skip first message
                if not flag_skip:
                    flag_skip = True
                    continue
                message_conv = [convert_message(i) for i in it["messages"]]
                print(message_conv)
                print(message_conv[-1])
                print("\n")
                self.wfile.write(bytes(json.dumps(message_conv[-1]) + "\n", "utf-8"))
        elif self.path == "/quiz/generate":
            quiz = generate_quiz(params.get('topic'), params.get('quantity', 4), params.get('choices', 4))
            self.wfile.write(bytes(json.dumps({'quiz': quiz}), "utf-8"))

if __name__ == "__main__":        
    webServer = HTTPServer((hostName, serverPort), MyServer)
    print("Server started http://%s:%s" % (hostName, serverPort))

    try:
        webServer.serve_forever()
    except KeyboardInterrupt:
        pass

    webServer.server_close()
    print("Server stopped.")