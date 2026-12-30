"""CLI entry point for the Planck Workbench Visualizer."""

from __future__ import annotations

import argparse
import sys
import threading
import webbrowser
from pathlib import Path

from .server import create_server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="planck-vis",
        description="Launch the Planck interactive quantum-chemistry workbench visualizer.",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="Optional file(s) (.json, .hfchk, .log, .cube, .xyz) or workspace directory to open.",
    )
    parser.add_argument("--port", type=int, default=5050, help="Port to serve on (default: 5050).")
    parser.add_argument("--host", default="127.0.0.1", help="Host address to bind (default: 127.0.0.1).")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the browser.")
    args = parser.parse_args(argv)

    workspace_root = Path.cwd()
    initial_files: list[Path] = []
    for raw in args.paths:
        p = Path(raw).resolve()
        if p.is_dir():
            workspace_root = p
        elif p.is_file():
            initial_files.append(p)
            workspace_root = p.parent
        else:
            print(f"error: path not found: {raw}", file=sys.stderr)
            return 1

    server, state = create_server(
        workspace_root=workspace_root,
        initial_paths=initial_files,
        host=args.host,
        port=args.port,
    )
    actual_port = server.server_address[1]
    url = f"http://{args.host}:{actual_port}"

    print(
        f"\n  Planck Visualizer Workbench\n"
        f"  ─────────────────────────────────────────\n"
        f"  Workspace : {state.workspace_root}\n"
        f"  Runs      : {len(state.run_order)} preloaded\n"
        f"  chkdump   : {state.volumetric.chkdump or 'not found (cube gen disabled)'}\n"
        f"  URL       : {url}\n",
        file=sys.stderr,
    )

    if not args.no_browser:
        threading.Timer(0.6, webbrowser.open, args=(url,)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Planck Visualizer.", file=sys.stderr)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
