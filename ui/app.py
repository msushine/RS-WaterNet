"""本地启动入口。python -B -m ui.app [--cpu] [--port 8765] [--no-browser]"""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging
import webbrowser
from pathlib import Path

import tornado.web
from tornado.httpserver import HTTPServer

from .experiments import REPORT, FIGURES, results
from .lab import Lab
from .reports import export
from .services import InputError, MAX_BYTES, WaterService

BASE = Path(__file__).resolve().parent
PUBLIC = {
    "/": ("templates/index.html", "text/html; charset=utf-8"),
    "/app.css": ("static/app.css", "text/css; charset=utf-8"),
    "/lab.css": ("static/lab.css", "text/css; charset=utf-8"),
    "/lab.js": ("static/lab.js", "text/javascript; charset=utf-8"),
    "/app.js": ("static/app.js", "text/javascript; charset=utf-8"),
    "/brand.svg": ("static/brand.svg", "image/svg+xml"),
}


class LocalHandler(tornado.web.RequestHandler):
    def set_default_headers(self):
        self.set_header("X-Content-Type-Options", "nosniff")
        self.set_header("Cache-Control", "no-store")
        self.set_header("Referrer-Policy", "no-referrer")
        self.set_header("Cross-Origin-Resource-Policy", "same-origin")
        self.set_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob: data:; "
                        "style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")

    def prepare(self):
        address = self.settings["address"]
        entry = self.request.method == "GET" and self.request.path == "/"
        if self.request.host != address or (not entry and self.request.headers.get("Sec-Fetch-Site") == "cross-site"):
            raise tornado.web.HTTPError(403)
        origin = self.request.headers.get("Origin")
        if origin and origin != "http://" + address:
            raise tornado.web.HTTPError(403)
        if self.request.method == "POST" and self.request.headers.get("X-RS-Local") != "1":
            raise tornado.web.HTTPError(403)

    def write_error(self, status_code, **kwargs):
        msg = {403: "只接受本机页面请求。", 404: "找不到此资源。", 405: "请求方式不支持。"}
        self.finish(dict(error=msg.get(status_code, "操作失败，请检查本机终端的错误信息。")))

    def binary(self, data, name):
        self.set_header("Content-Type", "image/jpeg" if data[:2] == b"\xff\xd8" else "image/png")
        if self.get_query_argument("download", "") == "1":
            self.set_header("Content-Disposition", 'attachment; filename="' + name + '"')
        self.finish(data)

    async def run_service(self, fn, *args):
        try:
            return await asyncio.get_running_loop().run_in_executor(self.settings["pool"], fn, *args)
        except InputError as exc:
            self.set_status(400)
            self.finish(dict(error=str(exc)))
            raise tornado.web.Finish() from exc

    async def get(self):
        path = self.request.path
        service = self.settings["service"]
        arg = self.get_query_argument
        if path in PUBLIC:
            file, mime = PUBLIC[path]
            self.set_header("Content-Type", mime)
            self.finish((BASE / file).read_bytes())
        elif path == "/example-image":
            key = arg("part")
            data = await self.run_service(self.settings["lab"].asset, arg("token"), key)
            self.binary(data, "example-" + key + (".jpg" if data.startswith(b"\xff\xd8") else ".png"))
        elif path == "/api/info":
            self.finish(service.info())
        elif path == "/api/records":
            self.finish(dict(records=await self.run_service(service.records)))
        elif path == "/api/study":
            self.finish(await self.run_service(results))
        elif path == "/figure" and arg("name") in FIGURES:
            file = arg("name")
            self.binary((REPORT / file).read_bytes(), file)
        elif path == "/sample":
            file = await self.run_service(service.sample, arg("id"))
            self.binary(file.read_bytes(), file.name)
        elif path in ("/copy", "/source", "/transfer"):
            uid = arg("id")
            rec = await self.run_service(service.records, uid)
            if path == "/transfer":
                name = arg("condition")
                _, data = await self.run_service(service.simulate, uid, name)
                self.binary(data, uid + "-" + name + (".jpg" if "jpeg" in name else ".png"))
            else:
                data = await self.run_service(service.copy if path == "/copy" else service.preview, rec)
                self.binary(data, uid + (".png" if path == "/copy" else "-source." +
                                         ("jpg" if data.startswith(b"\xff\xd8") else "png")))
        else:
            raise tornado.web.HTTPError(404)

    async def post(self):
        arg = self.get_body_argument
        service = self.settings["service"]
        files = self.request.files.get("file", [])
        upload = (files[0].body, files[0].filename) if files else None
        if self.request.path == "/api/stop":
            stop = self.settings.get("stop")
            if stop is None or arg("confirm", "") != "stop-local-ui":
                raise tornado.web.HTTPError(403)
            self.finish({"stopped": True})
            asyncio.get_running_loop().call_later(.25, stop.set)
            return
        if self.request.path == "/api/export":
            filename, mime, raw = await self.run_service(
                export, service, self.settings["lab"], arg("format"), arg("token", ""),
                arg("id", ""), arg("fields", ""), arg("selected", ""))
            self.set_header("Content-Type", mime)
            self.set_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.finish(raw)
            return
        if self.request.path == "/api/live":
            data = await self.run_service(self.settings["lab"].run, arg("case", ""), arg("sample", ""),
                                          upload, arg("condition", ""), arg("uid", ""))
        elif self.request.path == "/api/issue":
            data = await self.run_service(service.issue, arg("method"), arg("recipient"), arg("token"),
                                          arg("sample", ""), upload)
        elif self.request.path == "/api/verify":
            data = await self.run_service(service.verify, upload, arg("method", "auto"))
        elif self.request.path == "/api/simulate":
            data, _ = await self.run_service(service.simulate, arg("id"), arg("condition"))
        else:
            raise tornado.web.HTTPError(404)
        self.finish(data)


def make_app(service, pool, port, stop=None):
    return tornado.web.Application([(r"/.*", LocalHandler)], service=service, lab=Lab(service), pool=pool,
                                   address=f"127.0.0.1:{port}", stop=stop, debug=False)


async def serve(port, cpu, browser):
    print("正在校验权重、加载 RS-WaterNet …")
    try:
        service = WaterService(cpu=cpu)
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(f"启动失败，请检查权重与数据索引。{exc}") from exc
    url = f"http://127.0.0.1:{port}/"
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="rswater") as pool:
        stop = asyncio.Event()
        server = HTTPServer(make_app(service, pool, port, stop), max_body_size=MAX_BYTES + 65536)
        try:
            server.listen(port, address="127.0.0.1")
        except OSError as exc:
            raise SystemExit(f"无法监听本机端口 {port}。请检查是否已启动，或用 ui.cmd --port 8766。") from exc
        status = "模型就绪" if service.checkpoint else "仅 DCT-QIM 就绪（未安装 V1/V2 权重）"
        print(f"{status} · {service.device.upper()} | {url} | Ctrl+C 停止")
        if browser:
            asyncio.get_running_loop().call_later(0.2, webbrowser.open, url)
        try:
            await stop.wait()
        finally:
            server.stop()
            await server.close_all_connections()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("端口应在 1 到 65535 之间")
    logging.basicConfig(level=logging.WARNING)
    try:
        asyncio.run(serve(args.port, args.cpu, not args.no_browser))
    except KeyboardInterrupt:
        print("已停止本机服务。")
