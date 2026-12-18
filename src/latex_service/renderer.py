# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2019-2020 Andrew Rechnitzer
# Copyright (C) 2019-2026 Colin B. Macdonald
# Copyright (C) 2021 Forest Kobayashi
# Copyright (C) 2026 Deep Shah
# Copyright (C) 2026 Aidan Murphy

"""Tools for working with TeX."""

import os
import subprocess
import tempfile
import time
from pathlib import Path
from textwrap import dedent

MAX_PNG_BYTES = 10_000_000


def _run_tex(
    cmd: list[str], *, cwd: str, env: dict[str, str], timeout: float
) -> tuple[int | None, str]:
    """Run a tool with stdout and stderr discarded.

    Return its exit code and an empty string. The exit code is None if the
    direct process times out. Starting the process can raise OSError. A timeout
    does not guarantee that descendants have stopped.
    """
    try:
        p = subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            text=True,
            errors="replace",
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None, ""
    return p.returncode, ""


def texFragmentToPNG(
    fragment: str, *, dpi: int = 225, timeout: float = 30.0
) -> tuple[bool, bytes | str]:
    """Process a fragment of latex and produce a png image.

    Args:
        fragment: a string of text to be rendered with LaTeX.

    Keyword Args:
        dpi: controls the resolution of the image by setting
            the dots-per-inch.  Defaults: 225.
        timeout: total seconds allowed for the subprocesses.
            Defaults: 30.

    Returns:
        tuple: `(True, imgdata)` or `(False, error_msg)` where `imgdata`
        is the raw contents of a PNG file, and `error_msg` is
        (currently) a string, but this could change in the future.

    Filesystem and subprocess startup errors can raise OSError. Encoding the
    fragment can raise UnicodeError. The deadline covers subprocess execution,
    not all filesystem operations or subprocess descendants.
    """
    head = dedent(r"""
        \documentclass[12pt]{article}
        \usepackage[letterpaper, textwidth=5in]{geometry}
        \usepackage{amsmath, amsfonts}
        \usepackage{xcolor}
        \usepackage[active]{preview}
        \begin{document}
        \begin{preview}
        \color{red}
        %
        """).lstrip()

    foot = dedent(r"""
        %
        \end{preview}
        \end{document}
        """).lstrip()

    tex = head + fragment + "\n" + foot

    deadline = time.monotonic() + timeout

    # make a temp dir to build latex in
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(Path(tmpdir) / "frag.tex", "w", encoding="utf-8") as fh:
            fh.write(tex)

        # Deliberately minimal env: don't hand PLOM_SECRET_KEY, DB
        # passwords, etc. to TeX. TeX file restrictions are not a sandbox.
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": tmpdir,
            "TMPDIR": tmpdir,
            "TEXMFOUTPUT": tmpdir,
            "openin_any": "p",
            "openout_any": "p",
        }

        # we do 4 passes with plain latex
        # we used to use `latexmk` but it spawns child processes: keep it simple
        for _ in range(4):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return (False, "LaTeX compilation timed out")
            returncode, _ = _run_tex(
                [
                    "latex",
                    "-interaction=nonstopmode",
                    "-no-shell-escape",
                    "-output-format=dvi",
                    "frag.tex",
                ],
                cwd=tmpdir,
                env=env,
                timeout=remaining,
            )
            if returncode != 0:
                if returncode is None:
                    return (False, "LaTeX compilation timed out")
                return (False, "LaTeX compilation failed")

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return (False, "LaTeX compilation timed out")
        returncode, _ = _run_tex(
            [
                "dvipng",
                "--width",
                "--picky",
                "-q",
                "--nogs",
                "--norawps",
                "-D",
                str(dpi),
                "-bg",
                "Transparent",
                "frag.dvi",
                "-o",
                "frag.png",
            ],
            cwd=tmpdir,
            env=env,
            timeout=remaining,
        )
        if returncode != 0:
            return (False, "LaTeX image conversion failed")

        with open(Path(tmpdir) / "frag.png", "rb") as f:
            data = f.read(MAX_PNG_BYTES + 1)
        if len(data) > MAX_PNG_BYTES or not data.startswith(b"\x89PNG\r\n\x1a\n"):
            return (False, "Invalid image output")
        return (True, data)


