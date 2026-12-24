#!/usr/bin/env python3
"""Synthetic llama.cpp HTTP and streaming fixture, launched by the real runner."""

import argparse
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


class Handler(BaseHTTPRequestHandler):
    def authorized(self):
        if self.headers.get('Authorization') == 'Bearer ' + key:
            return True
        self.send_error(401)
        return False

    def reply(self, body):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def do_GET(self):
        if not self.authorized():
            return
        if self.path == '/health':
            self.reply({'status': 'ok'})
        elif self.path == '/props':
            self.reply({'default_generation_settings': {'n_ctx': args.c}})
        else:
            self.send_error(404)

    def do_POST(self):
        if not self.authorized():
            return
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if self.path == '/apply-template':
            self.reply({'prompt': 'user ' + body['messages'][0]['content'] + ' end'})
        elif self.path == '/tokenize':
            self.reply({'tokens': [1] * len(body['content'].split())})
        elif self.path == '/v1/chat/completions':
            self.chat(body)
        elif self.path == '/completion' and body['stream']:
            self.complete(body)
        else:
            self.send_error(404)

    def chat(self, body):
        message = body['messages'][-1]
        if message['role'] == 'tool':
            self.reply({'choices': [dict(message=dict(content='37'), finish_reason='length')]})
        elif body.get('tools'):
            call = dict(id='test', function=dict(name='stock_count', arguments='{"sku":"B42"}'))
            self.reply(
                {'choices': [dict(message=dict(tool_calls=[call]), finish_reason='tool_calls')]}
            )
        else:
            content = message['content']
            answer = 'READY' if 'READY' in content else '97.20' if 'tax' in content else '35'
            self.reply({'choices': [dict(message=dict(content=answer), finish_reason='stop')]})

    def complete(self, body):
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        count, n = len(body['prompt']), body['n_predict']
        text = {8: 'OK', 64: 'QZ5716 HW8429 TP3207'}.get(
            n, ' '.join(f'fixture{i}' for i in range(80))
        )
        winner = args.m.endswith('winner.gguf')
        if winner and args.ctv == 'q8_0':
            time.sleep(0.06)
        self.event(dict(content=text, stop=False))
        if args.m.endswith('broken.gguf') and n == 256:
            return
        if args.m.endswith('stop.gguf') and n == 256:
            (Path(os.environ['TEST_OUT']) / 'STOP').touch()
            time.sleep(4)
        interrupted = Path.home() / 'interrupted'
        if (
            args.m.endswith('resume.gguf')
            and args.ctv == 'q4_0'
            and n == 256
            and not interrupted.exists()
        ):
            interrupted.touch()
            return
        slower = (args.ctv == 'q4_0') != winner
        time.sleep(0.20 if slower else 0.10)
        cached = count - 30 if n == 256 else 0
        if cached and args.m.endswith('drift.gguf'):
            cached -= int((Path(args.m).parent / 'first-panel').exists())
        timing = dict(
            cache_n=cached, prompt_n=count - cached, predicted_n=n, predicted_per_second=50
        )
        self.event(dict(stop=True, tokens_evaluated=count, timings=timing))

    def event(self, data):
        self.wfile.write(f'data: {json.dumps(data)}\n\n'.encode())
        self.wfile.flush()


if __name__ == '__main__':
    if '--version' in sys.argv:
        print('synthetic server')
        sys.exit()
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', choices=['127.0.0.1'], required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--api-key-file', required=True)
    parser.add_argument('-c', type=int, required=True)
    parser.add_argument('-ctk', required=True)
    parser.add_argument('-ctv', required=True)
    parser.add_argument('-m', required=True)
    args, _ = parser.parse_known_args()
    key = Path(args.api_key_file).read_text().strip()
    with HTTPServer((args.host, args.port), Handler) as server:
        pid_file = Path(args.m).parent / 'compute'
        if not args.m.endswith('invisible.gguf'):
            pid_file.write_text(str(os.getpid()))
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            if args.m.endswith('drift.gguf'):
                (Path(args.m).parent / 'first-panel').touch()
            print('fixture stopped', flush=True)
        finally:
            pid_file.unlink(missing_ok=True)
