import argparse
import json

from lintel_guard import load, proxy


def build_parser():
    parser = argparse.ArgumentParser(prog="lintel-guard")
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_parser = subparsers.add_parser("serve")
    serve_parser.add_argument("--upstream", default="http://127.0.0.1:11434/v1")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8787)
    serve_parser.add_argument("--weights", default=None)
    serve_parser.add_argument("--threshold", type=float, default=None)

    check_parser = subparsers.add_parser("check")
    check_parser.add_argument("text")
    check_parser.add_argument("--weights", default=None)
    check_parser.add_argument("--threshold", type=float, default=None)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "serve":
        proxy.serve(
            upstream=args.upstream,
            host=args.host,
            port=args.port,
            weights=args.weights,
            threshold=args.threshold,
        )
    elif args.command == "check":
        guard = load(weights=args.weights, threshold=args.threshold)
        print(json.dumps(guard.check(args.text)))


if __name__ == "__main__":
    main()
