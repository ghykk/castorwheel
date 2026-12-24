# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""Where text goes, and how it looks.

Results go to standard output. Progress and diagnostics go through `logging` to standard error,
or to the system log. Rich styling is used only on an interactive terminal. Everywhere else,
such as a pipe, a file, cron, journald or syslog, lines are plain: no escape sequences and no
progress that redraws itself.
"""

import logging
import os
import sys
from logging.handlers import SysLogHandler
from pathlib import Path
from typing import TextIO

from rich.console import Console
from rich.highlighter import NullHighlighter
from rich.logging import RichHandler

LOG = logging.getLogger("castorwheel")
SYSLOG_SOCKET = "/dev/log"


def interactive(stream: TextIO) -> bool:
    """Whether a person is reading this stream on a terminal that understands styling."""
    try:
        return stream.isatty() and os.environ.get("TERM", "") != "dumb"
    except (AttributeError, ValueError):  # a closed or stand-in stream
        return False


def setup_logging(
    *,
    verbose: bool = False,
    quiet: bool = False,
    plain: bool = False,
    syslog: str | None = None,
    stream: TextIO | None = None,
) -> logging.Handler:
    """Send castorwheel's log to one place, in the form that place can show."""
    stream = sys.stderr if stream is None else stream
    handler: logging.Handler
    if syslog is not None:
        if not Path(syslog).exists():  # the handler itself would only drop every line
            raise RuntimeError(f"cannot reach the system log at {syslog}")
        handler = SysLogHandler(address=syslog)
        handler.setFormatter(logging.Formatter("castorwheel[%(process)d]: %(message)s"))
    elif interactive(stream) and not plain:
        handler = RichHandler(
            console=Console(file=stream),
            show_path=False,
            markup=False,
            highlighter=NullHighlighter(),
            log_time_format="[%X]",
        )
    else:
        # journald stamps each line itself; a file or a pipe does not
        stamped = "JOURNAL_STREAM" not in os.environ
        form = "%(asctime)s %(levelname)s %(message)s" if stamped else "%(levelname)s %(message)s"
        handler = logging.StreamHandler(stream)
        handler.setFormatter(logging.Formatter(form, "%Y-%m-%d %H:%M:%S"))
    for old in LOG.handlers:
        old.close()
    LOG.handlers[:] = [handler]
    LOG.setLevel(logging.WARNING if quiet else logging.DEBUG if verbose else logging.INFO)
    LOG.propagate = False
    return handler


class Out:
    """Results, on standard output: styled for a person, plain for a program."""

    def __init__(self, *, plain: bool = False, stream: TextIO | None = None) -> None:
        self.stream = sys.stdout if stream is None else stream
        styled = interactive(self.stream) and not plain
        self.console = Console(file=self.stream, highlight=False) if styled else None

    def line(self, text: str = "", style: str | None = None) -> None:
        if self.console is None:
            print(text, file=self.stream)
        else:
            self.console.print(text, style=style, markup=False, soft_wrap=True)
