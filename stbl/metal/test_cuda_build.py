"""The CUDA build gets what it gets on main (docs/metal.md, step E1): make runs the same commands on Linux, and every file that they read has
the same text without its __APPLE__ blocks. This needs no CUDA toolchain, so that a change made on a Mac can be checked there; where there is
one, scripts/cmp_build.sh compares the libraries themselves. On a Mac, from the top of the repository:

    python3 stbl/metal/test_cuda_build.py             the working tree against the commit where its branch left main
    python3 stbl/metal/test_cuda_build.py REVISION    against another commit
"""
import difflib
import os
import re
import shutil
import subprocess
import sys
import tempfile

TOP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GOALS = ([], ["libstbl.so", "entconv", "entxconv", "f12conv", "f12resconv", "img_resize.o", "clean"])  # ([]: a make without a goal)
COMMANDS = "make's commands"
# changes of the working tree: what, in which file of stbl/, how, and whether the CUDA build gets something else by it
EXAMPLES = (
    ("comments, an empty line and a block for a Mac", "ops/common.cuh", lambda t: t + "\n  // x\n#ifdef __APPLE__\nint x;\n#endif\n", False),
    ("a line of code in a header", "ops/common.cuh", lambda t: t + "int x;\n", True),
    ("a block for a Mac that Linux gets", "core/leaf.cu", lambda t: t.replace("#ifndef __APPLE__", "#ifdef __APPLE__", 1), True),
    ("a comment that goes on in the next line", "core/leaf.cu", lambda t: t.replace("\nstruct ", "\n// x \\\nstruct ", 1), True),
    ("a file that a pattern of the Makefile finds", "models/mistral_large5/new.cpp", lambda t: "", True),
    ("the directory of a model", "models/new/model.cuh", lambda t: "", True),
    ("an option of the compiler", "Makefile", lambda t: t.replace("-O2", "-O3", 1), True),
    ("the Makefile's part for a Mac on Linux too", "Makefile", lambda t: t.replace("ifeq ($(shell uname -s),Darwin)", "ifeq (1,1)"), True),
)


def git(*args):
    r = subprocess.run(["git", "-C", TOP, *args], capture_output=True)
    if r.returncode:
        sys.exit(f"test_cuda_build: git {' '.join(args)}: {r.stderr.decode().strip()}")
    return r.stdout


def seen(tree, uname):
    """What the CUDA build of a tree gets: {COMMANDS: the words of make's commands, one to a line; a file of stbl/: its text without the
    __APPLE__ blocks}, and the units and the names in #include "..." that are no file of the tree"""
    root, env = os.path.join(tree, "stbl"), {**os.environ, "PATH": uname + os.pathsep + os.environ["PATH"]}
    words = []
    for goal in GOALS:
        r = subprocess.run(["make", "-n", "-B", *goal], cwd=root, env=env, capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"test_cuda_build: make -n {' '.join(goal)} fails in the {os.path.basename(tree)} tree: {r.stderr.strip()}")
        words += r.stdout.split()
    got, lost = {COMMANDS: "\n".join(words)}, set()
    dirs = sorted({w[2:] for w in words if w.startswith("-I")})
    todo = {w for w in words if w.endswith((".cu", ".cpp"))}
    while todo:
        f = todo.pop()
        path = os.path.join(root, f)
        if not os.path.isfile(path):  # a unit that the commands write first
            lost.add(f"{f} ({COMMANDS})")
            continue
        with open(path, "rb") as h:
            b = h.read()
        if b"__APPLE__" in b:
            r = subprocess.run(["unifdef", "-U__APPLE__", path], capture_output=True)
            if r.returncode not in (0, 1):  # (1: it left something out)
                sys.exit(f"test_cuda_build: {r.stderr.decode()}")
            b = r.stdout
        got[f] = b.decode(errors="surrogateescape")
        for kind, name in re.findall(r'^[ \t]*#[ \t]*include[ \t]*(["<])([^">\n]+)', got[f], re.M):
            at = [os.path.normpath(os.path.join(d, name)) for d in [os.path.dirname(f)] * (kind == '"') + dirs]
            at = [p for p in at if os.path.isfile(os.path.join(root, p))]
            if at and at[0] not in got:
                todo.add(at[0])
            elif not at and kind == '"':
                lost.add(f"{name} ({f})")
    return got, lost


def code(text):
    """The lines of a text but for the empty ones and those that are a comment to their end and no further"""
    return [x for x in (text or "").split("\n") if x.strip() and not (x.lstrip().startswith("//") and "*/" not in x and not x.endswith("\\"))]


def differences(a, b):
    """{what is not the same in two results of seen(): the lines in question}"""
    diff = {}
    for k in sorted(a.keys() | b.keys()):
        if a.get(k) != b.get(k) and (k not in a or k not in b or code(a[k]) != code(b[k])):
            lines = difflib.unified_diff(code(a.get(k)), code(b.get(k)), lineterm="", n=0)
            diff[k] = [x[:150] for x in lines if not x.startswith(("---", "+++", "@@"))] or ["(a file on one side only)"]
    return diff


def main():
    if missing := [t for t in ("git", "make", "tar", "unifdef") if not shutil.which(t)]:
        sys.exit("test_cuda_build: needs " + " and ".join(missing) + " (macOS has them with Xcode)")
    base = sys.argv[1] if len(sys.argv) > 1 else git("merge-base", "main", "HEAD").decode().strip()
    failed = []

    def say(name, ok, detail=()):
        print(("ok   " if ok else "FAIL ") + name + "".join(f"\n       {x}" for x in detail if not ok))
        if not ok:
            failed.append(name)

    with tempfile.TemporaryDirectory(prefix="stbl-test-") as d:
        old, new, uname = (os.path.join(d, x) for x in ("old", "new", "bin"))
        for x in (old, new, uname):
            os.mkdir(x)
        with open(os.path.join(uname, "uname"), "w") as f:  # a DGX Spark's
            f.write('#!/bin/sh\n[ "$1" = -m ] && echo aarch64 || echo Linux\n')
        os.chmod(f.name, 0o755)
        subprocess.run(["tar", "x", "-C", old], input=git("archive", base, "stbl"), check=True)
        for f in git("ls-files", "-z", "-c", "-o", "--exclude-standard", "stbl").decode().split("\0"):  # new files too
            if os.path.isfile(os.path.join(TOP, f)):  # (one that was removed is still in git's list)
                os.makedirs(os.path.dirname(os.path.join(new, f)), exist_ok=True)
                shutil.copy(os.path.join(TOP, f), os.path.join(new, f))

        print("against " + git("log", "-1", "--format=%h %s", base).decode().strip())
        (a, lost_a), (b, lost_b) = seen(old, uname), seen(new, uname)
        diff = differences(a, b)
        say(f"make runs the same {a[COMMANDS].count(chr(10)) + 1} words of commands on Linux", COMMANDS not in diff, diff.pop(COMMANDS, [])[:20])
        with_blocks = sum(not os.path.exists(os.path.join(old, "stbl", f)) or open(os.path.join(old, "stbl", f), "rb").read()
                          != open(os.path.join(new, "stbl", f), "rb").read() for f in b if f != COMMANDS)
        say(f"the {len(b) - 1} files that they read have the same code for it ({with_blocks} have changes, in __APPLE__ blocks and comments)",
            len(a) > 300 and not diff, [f"{f}: {x}" for f, xs in diff.items() for x in xs[:6]][:40])
        say("each file that they name or include is one of them", not lost_a | lost_b, sorted(lost_a | lost_b)[:10])
        # (the blocks move the lines below them)
        by_line = [f for f, t in b.items() if re.search(r"__LINE__|__builtin_LINE|source_location|\bassert\s*\(|^-(g|G|lineinfo)$", "\n".join(code(t)), re.M)]
        say("no number of a line gets into the library", not by_line, by_line[:10])

        uncaught = 0
        for what, name, change, other in EXAMPLES:
            path = os.path.join(new, "stbl", name)
            before = open(path).read() if os.path.exists(path) else None
            after = change(before)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(after)
            ok = after != before and bool(differences(b, seen(new, uname)[0])) == other
            print(("ok   " if ok else "FAIL ") + ("counter-example, caught: " if other else "no difference: ") + what)
            uncaught += not ok
            if before is None:
                os.remove(path)
            else:
                with open(path, "w") as f:
                    f.write(before)

    print(f"test_cuda_build: {len(failed)} failed, {uncaught} counter-examples not caught")
    return 1 if failed or uncaught else 0


if __name__ == "__main__":
    sys.exit(main())
