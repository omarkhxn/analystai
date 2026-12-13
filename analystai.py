"""AnalystAI command line.

    python analystai.py data.csv --question "Do online orders differ from store orders?"
    python analystai.py ask runs/<folder> "why did you drop those rows?"
"""
import argparse
import sys

from aai import ask, llm, pipeline


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "ask":
        p = argparse.ArgumentParser(prog="analystai.py ask", description="Ask about a finished run.")
        p.add_argument("run_folder")
        p.add_argument("question")
        p.add_argument("--no-ai", action="store_true", help="keyword search only, even if a key is set")
        args = p.parse_args(argv[1:])
        result = ask.answer(args.run_folder, args.question, use_ai=not args.no_ai)
        print(result["answer"])
        print(f"\n(mode: {result['mode']})")
        return 0

    p = argparse.ArgumentParser(prog="analystai.py", description="Checked data analysis.")
    p.add_argument("file", help=".csv or .xlsx file")
    p.add_argument("--question", required=True, help="the question to answer, in plain words")
    p.add_argument("--out", help="output folder (default: runs/<file>_<time>)")
    p.add_argument("--rules", help="JSON file that overrides the data-quality rules")
    p.add_argument("--no-ai", action="store_true", help="never call Claude, even if a key is set")
    args = p.parse_args(argv)

    print("AI planner:", "on (key found)" if (llm.have_key() and not args.no_ai) else "off (rule-based planner)")
    out = pipeline.run(args.file, args.question, out=args.out, rules_path=args.rules, use_ai=not args.no_ai)
    print(f"Done. Output folder: {out}")
    print(f"Read {out / 'report.md'} first.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
