"""Command line entry point: `membannk`.

    membannk                         start the desktop app + local MCP server
    membannk --tunnel                ... and expose it through ngrok with a secret URL
    membannk --behind-proxy          serve under the secret path, no ngrok of its own
                                     (when nginx/Caddy + an existing tunnel route to it)
    membannk --set-ngrok-token TOKEN save your ngrok authtoken (once)
    membannk --show-url              print the MCP URL(s) without starting anything
    membannk --new-secret            replace the secret path (old public URLs stop working)
"""

import argparse
import os
import secrets
import sys

from . import __version__

CONFIG_DIR = os.path.expanduser("~/.membannk")
NGROK_TOKEN_FILE = os.path.join(CONFIG_DIR, "ngrok_auth")
PATH_TOKEN_FILE = os.path.join(CONFIG_DIR, "path_token")
DOMAIN_FILE = os.path.join(CONFIG_DIR, "ngrok_domain")


def _write_private(path: str, value: str) -> None:
    os.makedirs(CONFIG_DIR, mode=0o700, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(value.strip() + "\n")


def _read(path: str) -> str:
    if os.path.exists(path):
        with open(path) as f:
            return f.read().strip()
    return ""


def _path_token(renew: bool = False) -> str:
    token = "" if renew else _read(PATH_TOKEN_FILE)
    if not token:
        token = secrets.token_urlsafe(24)
        _write_private(PATH_TOKEN_FILE, token)
    return token


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="membannk", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tunnel", action="store_true",
                   help="expose the MCP server through ngrok (for ChatGPT / Gemini / claude.ai)")
    p.add_argument("--behind-proxy", action="store_true",
                   help="require the secret path but don't open ngrok (a reverse proxy "
                        "forwards /<secret>/... here unchanged)")
    p.add_argument("--port", type=int, default=int(os.environ.get("MEMBANNK_PORT", "8000")))
    p.add_argument("--domain", help="your static ngrok domain (saved for next time)")
    p.add_argument("--set-ngrok-token", metavar="TOKEN", help="save your ngrok authtoken and exit")
    p.add_argument("--show-url", action="store_true", help="print the MCP URL(s) and exit")
    p.add_argument("--new-secret", action="store_true",
                   help="generate a new secret URL path and exit")
    p.add_argument("--nuke", metavar="CONFIRM",
                   help='wipe ALL MemBannk memory; pass --nuke "NUKE MEMBANNK" '
                        "(server must be stopped; backup written first)")
    p.add_argument("--version", action="version", version=f"membannk {__version__}")
    args = p.parse_args(argv)

    if args.nuke is not None:
        if args.nuke != "NUKE MEMBANNK":
            sys.exit('Nuke refused. Run: membannk --nuke "NUKE MEMBANNK"')
        # File-level wipe for when the server is stopped. Backs up the data
        # dir contents (minus the index vectors) as JSON first via app logic
        # is not possible headless, so archive the whole data dir as a zip.
        import shutil, time
        from .app import APP_DATA_DIR
        if os.path.isdir(APP_DATA_DIR):
            stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            backup = shutil.make_archive(
                os.path.join(os.path.dirname(APP_DATA_DIR.rstrip("/")),
                             f"membannk-nuke-backup-{stamp}"),
                "zip", root_dir=os.path.dirname(APP_DATA_DIR.rstrip("/")),
                base_dir=os.path.basename(APP_DATA_DIR.rstrip("/")))
            shutil.rmtree(APP_DATA_DIR)
            print(f"Nuked {APP_DATA_DIR}. Backup zip: {backup}")
        else:
            print(f"Nothing to nuke: {APP_DATA_DIR} does not exist.")
        return
    if args.set_ngrok_token:
        _write_private(NGROK_TOKEN_FILE, args.set_ngrok_token)
        print(f"Saved ngrok authtoken to {NGROK_TOKEN_FILE}")
        return
    if args.new_secret:
        _path_token(renew=True)
        print("New secret path saved. Update the MCP URL in your assistants (membannk --show-url).")
        return
    if args.domain:
        _write_private(DOMAIN_FILE, args.domain)

    os.environ["MEMBANNK_PORT"] = str(args.port)
    domain = os.environ.get("MEMBANNK_NGROK_DOMAIN") or _read(DOMAIN_FILE)
    if domain:
        os.environ["MEMBANNK_NGROK_DOMAIN"] = domain

    if args.tunnel or args.show_url or args.behind_proxy:
        # Anything reachable from the internet must sit behind a secret path.
        os.environ.setdefault("MEMBANNK_PATH_TOKEN", _path_token())

    if args.show_url:
        base = f"/{os.environ['MEMBANNK_PATH_TOKEN']}"
        print(f"Local:  http://127.0.0.1:{args.port}/mcp  (when started without --tunnel)")
        print(f"Local:  http://127.0.0.1:{args.port}{base}/mcp  (with --tunnel or --behind-proxy)")
        if domain:
            print(f"Public: https://{domain.removeprefix('https://').strip('/')}{base}/mcp")
        else:
            print("Public: shown in the app window once `membannk --tunnel` is running "
                  "(set --domain to keep it fixed)")
        return

    if args.tunnel:
        os.environ["MEMBANNK_TUNNEL"] = "1"
        if not (os.environ.get("NGROK_AUTHTOKEN") or _read(NGROK_TOKEN_FILE)):
            sys.exit("No ngrok authtoken yet. Get one at https://dashboard.ngrok.com/get-started/"
                     "your-authtoken and run:  membannk --set-ngrok-token <token>")

    # Import after the environment is set: app.py reads its settings at import time.
    from .app import main as run_app
    run_app()


if __name__ == "__main__":
    main()
