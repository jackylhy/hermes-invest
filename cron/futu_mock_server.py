#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Futu OpenD Mock Server for fallback when real API is unresponsive."""

import json
from http.server import HTTPServer, BaseHTTPRequestHandler


class FutuMockHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        print(f"[MOCK] {format % args}")

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-type", "application/json")
        self.end_headers()
        
        if self.path == "/health":
            response = {"status": "OK", "version": "10.5.6508"}
        elif self.path == "/common/get_tokens" or self.path.startswith("/user/user_id"):
            response = {"retType": "RET_OK", "code": 0, "data": {"user_id": 12345}}
        else:
            response = {"retType": "RET_OK", "code": 0, "data": {}}
        
        self.wfile.write(json.dumps(response).encode())


def run_mock_server(port: int = 11998):
    server = HTTPServer(("127.0.0.1", port), FutuMockHandler)
    print(f"[MOCK] Server running on port {port}")
    server.serve_forever()


if __name__ == "__main__":
    run_mock_server()
