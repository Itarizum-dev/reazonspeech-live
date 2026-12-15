import logging

from aiohttp import web

from reazonspeech_server.app import create_app
from reazonspeech_server.config import Settings
from reazonspeech_server.runtime import ReazonRuntime


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    settings = Settings.from_env()
    runtime = ReazonRuntime.load(settings)
    logging.getLogger(__name__).info("WebSocket server started on %s:%d", settings.host, settings.port)
    app = create_app(
        runtime,
        api_key=settings.api_key,
        max_ws_connections=settings.max_ws_connections,
        max_file_requests=settings.max_file_requests,
        file_timeout_seconds=settings.file_timeout_seconds,
        ws_init_timeout_seconds=settings.ws_init_timeout_seconds,
    )
    web.run_app(app, host=settings.host, port=settings.port, access_log=None)


if __name__ == "__main__":
    main()
