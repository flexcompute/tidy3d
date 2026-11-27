"""Logging Configuration for Tidy3d."""

from __future__ import annotations

import sys
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal

from rich.console import Console
from rich.text import Text

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from os import PathLike
    from types import TracebackType
    from typing import IO

    from pydantic import BaseModel
    from rich.progress import Progress as RichProgress

    from tidy3d.compat import Self
# Note: "SUPPORT" and "USER" levels are meant for backend runs only.
# Logging in frontend code should just use the standard debug/info/warning/error/critical.
LogLevel = Literal["DEBUG", "SUPPORT", "USER", "INFO", "WARNING", "ERROR", "CRITICAL"]
LogValue = int | LogLevel

# Logging levels compatible with logging module
_level_value = {
    "DEBUG": 10,
    "SUPPORT": 12,
    "USER": 15,
    "INFO": 20,
    "WARNING": 30,
    "ERROR": 40,
    "CRITICAL": 50,
}

_level_name = {v: k for k, v in _level_value.items()}

DEFAULT_LEVEL = "WARNING"

DEFAULT_LOG_STYLES = {
    "DEBUG": None,
    "SUPPORT": None,
    "USER": None,
    "INFO": None,
    "WARNING": "red",
    "ERROR": "red bold",
    "CRITICAL": "red bold",
}

# Width of the console used for rich logging (in characters).
CONSOLE_WIDTH = 80


def _default_log_level_format(level: str, message: str) -> tuple[str, str]:
    """By default just return unformatted prefix and message."""
    return level, message


def _get_level_int(level: LogValue) -> int:
    """Get the integer corresponding to the level string."""
    if isinstance(level, int):
        return level

    if level not in _level_value:
        # We don't want to import ConfigError to avoid a circular dependency
        raise ValueError(
            f"logging level {level} not supported, must be "
            "'DEBUG', 'SUPPORT', 'USER', 'INFO', 'WARNING', 'ERROR', or 'CRITICAL'"
        )
    return _level_value[level]


class LogHandler:
    """Handle log messages depending on log level"""

    def __init__(
        self,
        console: Console,
        level: LogValue,
        log_level_format: Callable = _default_log_level_format,
        prefix_every_line: bool = False,
    ) -> None:
        self.level = _get_level_int(level)
        self.console = console
        self.log_level_format = log_level_format
        self.prefix_every_line = prefix_every_line

    def handle(self, level: int, level_name: str, message: str) -> None:
        """Output log messages depending on log level"""
        if level >= self.level:
            console = self.console
            offset = 4
            # sys._getframe instead of inspect.stack(), which reads the source of every frame
            if sys._getframe(offset - 1).f_code.co_filename.endswith("exceptions.py"):
                # We want the calling site for exceptions.py
                offset += 1
            prefix, msg = self.log_level_format(level_name, message)
            if self.prefix_every_line:
                wrapped_text = Text(msg, style="default")
                msgs = wrapped_text.wrap(console=console, width=console.width - len(prefix) - 2)
            else:
                msgs = [msg]
            for msg in msgs:
                console.log(
                    prefix,
                    msg,
                    sep=": ",
                    style=DEFAULT_LOG_STYLES[level_name],
                    _stack_offset=offset,
                )


class _ThreadState(threading.local):
    """Logger state each thread keeps separately; a new thread starts with no capture or
    consolidation in progress."""

    def __init__(self) -> None:
        self.counts: dict[int, int] | None = None
        self.capture_stack: list[dict[str, Any]] | None = None
        self.capture = False
        self.captured_warnings: list[dict[str, Any]] = []


class Logger:
    """Custom logger to avoid the complexities of the logging module.

    Notes
    -----
        The logger can be used in a context manager to avoid the emission of multiple messages. In this
        case, the first message in the context is emitted normally, but any others are discarded. When
        the context is exited, the number of discarded messages of each level is displayed with the
        highest level of the captures messages.

    Messages can also be captured for post-processing. That can be enabled through 'set_capture' to
    record warnings emitted during model validation (and other explicit begin/end capture regions,
    e.g. validation routines like ``validate_pre_upload``). A structured copy of captured warnings
    can then be recovered through 'captured_warnings'.

    Consolidation and capture are tracked per thread, so threads logging at the same time never
    count into or capture from each other. Output suppression follows the calling context
    (``contextvars``): it covers the calling thread and work run in a copy of its context, such
    as jobs submitted to ``Batch``'s thread pools, but not other threads.
    """

    _static_cache: set[str] = set()
    _static_cache_lock = threading.Lock()

    def __init__(self) -> None:
        self.handlers: dict[str, LogHandler] = {}
        self.suppression = True
        self.warn_once = False
        self._per_thread = _ThreadState()
        self._suppress_output: ContextVar[bool] = ContextVar("suppress_output", default=False)

    def set_capture(self, capture: bool) -> None:
        """Turn on/off tree-like capturing of log messages in the calling thread."""
        self._per_thread.capture = capture

    def captured_warnings(self) -> list[dict[str, Any]]:
        """Get the formatted list of captured log messages."""
        captured_warnings = self._per_thread.captured_warnings
        self._per_thread.captured_warnings = []
        return captured_warnings

    def __enter__(self) -> Self:
        """If suppression is enabled, enter a consolidation context (only a single message is
        emitted)."""
        if self.suppression and self._per_thread.counts is None:
            self._per_thread.counts = {}
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> Literal[False]:
        """Exist a consolidation context (report the number of messages discarded)."""
        if self._per_thread.counts is not None:
            total = sum(v for v in self._per_thread.counts.values())
            if total > 0:
                max_level = max(k for k, v in self._per_thread.counts.items() if v > 0)
                counts = [
                    f"{v} {_level_name[k]}" for k, v in self._per_thread.counts.items() if v > 0
                ]
            self._per_thread.counts = None
            if total > 0:
                noun = " messages." if total > 1 else " message."
                # Temporarily prevent capturing messages to emit consolidated summary
                stack = self._per_thread.capture_stack
                self._per_thread.capture_stack = None
                self.log(max_level, "Suppressed " + ", ".join(counts) + noun)
                self._per_thread.capture_stack = stack
        return False

    @contextmanager
    def suppress_output(self) -> Generator[None, None, None]:
        """Context manager to suppress all log output in the calling context.

        This is useful for speculative operations where validation failures are expected
        and their error messages should not be shown to the user. Work run in a copy of the
        calling context, such as jobs submitted to ``Batch``'s thread pools, is suppressed too;
        other threads keep logging.
        """
        token = self._suppress_output.set(True)
        try:
            yield
        finally:
            self._suppress_output.reset(token)

    def begin_capture(self) -> None:
        """Start capturing log stack for consolidated validation log.

        This method should be called before a validation routine starts. It must be followed by a
        corresponding 'end_capture'.
        """
        if not self._per_thread.capture:
            return

        stack_item = {"messages": [], "children": {}}
        if self._per_thread.capture_stack:
            self._per_thread.capture_stack.append(stack_item)
        else:
            self._per_thread.capture_stack = [stack_item]

    def abort_capture(self) -> None:
        """Undo the last ``begin_capture()`` call.

        This is used when validation fails before reaching the corresponding ``end_capture()``.
        """
        if not self._per_thread.capture_stack:
            return

        self._per_thread.capture_stack.pop()
        if len(self._per_thread.capture_stack) == 0:
            self._per_thread.capture_stack = None

    def end_capture(self, model: BaseModel) -> None:
        """End capturing log stack for consolidated validation log.

        This method should be called after a validation routine ends. It must follow a
        corresponding 'begin_capture'.
        """
        if not self._per_thread.capture_stack:
            return

        stack_item = self._per_thread.capture_stack.pop()
        if len(self._per_thread.capture_stack) == 0:
            self._per_thread.capture_stack = None

        # Check if this stack item contains any messages or children
        if len(stack_item["messages"]) > 0 or len(stack_item["children"]) > 0:
            stack_item["type"] = model.__class__.__name__

            # Set the path for each children
            model_fields = model.get_submodels_by_hash()
            for child_hash, child_dict in stack_item["children"].items():
                child_dict["parent_fields"] = model_fields.get(child_hash, [])

            # Are we at the bottom of the stack?
            if self._per_thread.capture_stack is None:
                # Yes, we're root
                self._parse_warning_capture(current_loc=[], stack_item=stack_item)
            else:
                # No, we're someone else's child
                hash_ = hash(model)
                self._per_thread.capture_stack[-1]["children"][hash_] = stack_item

    def _parse_warning_capture(self, current_loc: list[Any], stack_item: dict[str, Any]) -> None:
        """Process capture tree to compile formatted captured warnings."""

        if "parent_fields" in stack_item:
            for field in stack_item["parent_fields"]:
                if isinstance(field, tuple):
                    # array field
                    new_loc = current_loc + list(field)
                else:
                    # single field
                    new_loc = [*current_loc, field]

                # process current level warnings
                for level, msg, custom_loc in stack_item["messages"]:
                    if level == "WARNING":
                        self._per_thread.captured_warnings.append(
                            {"loc": new_loc + custom_loc, "msg": msg}
                        )

                # initialize processing at children level
                for child_stack in stack_item["children"].values():
                    self._parse_warning_capture(current_loc=new_loc, stack_item=child_stack)

        else:  # for root object
            # process current level warnings
            for level, msg, custom_loc in stack_item["messages"]:
                if level == "WARNING":
                    self._per_thread.captured_warnings.append(
                        {"loc": current_loc + custom_loc, "msg": msg}
                    )

            # initialize processing at children level
            for child_stack in stack_item["children"].values():
                self._parse_warning_capture(current_loc=current_loc, stack_item=child_stack)

    def _log(
        self,
        level: int,
        level_name: str,
        message: str,
        *args: Any,
        log_once: bool = False,
        custom_loc: list | None = None,
        capture: bool = True,
    ) -> None:
        """Distribute log messages to all handlers"""

        # Skip all output if suppression is active (for speculative operations)
        if self._suppress_output.get():
            return

        # Check global cache if requested or if warn_once is enabled for warnings
        # (before composing/capturing to avoid duplicates)
        should_check_cache = log_once or (self.warn_once and level_name == "WARNING")
        if should_check_cache:
            # Use the message body before composition as key
            with self._static_cache_lock:
                if message in self._static_cache:
                    return
                self._static_cache.add(message)

        # Compose message
        if len(args) > 0:
            try:
                composed_message = message % args

            except Exception as e:
                composed_message = f"{message} % {args}\n{e}"
        else:
            composed_message = message

        # Capture all messages (even if suppressed later)
        if self._per_thread.capture_stack and capture:
            if custom_loc is None:
                custom_loc = []
            self._per_thread.capture_stack[-1]["messages"].append(
                (level_name, composed_message, custom_loc)
            )

        # Context-local logger emits a single message and consolidates the rest
        if self._per_thread.counts is not None:
            if len(self._per_thread.counts) > 0:
                self._per_thread.counts[level] = 1 + self._per_thread.counts.get(level, 0)
                return
            self._per_thread.counts[level] = 0

        # Forward message to handlers
        # Snapshot, as another thread may add or remove handlers meanwhile
        for handler in tuple(self.handlers.values()):
            handler.handle(level, level_name, composed_message)

    def log(self, level: LogValue, message: str, *args: Any, log_once: bool = False) -> None:
        """Log (message) % (args) with given level"""
        if isinstance(level, str):
            level_name = level
            level = _get_level_int(level)
        else:
            level_name = _level_name.get(level, "unknown")
        self._log(level, level_name, message, *args, log_once=log_once)

    def debug(self, message: str, *args: Any, log_once: bool = False) -> None:
        """Log (message) % (args) at debug level"""
        self._log(_level_value["DEBUG"], "DEBUG", message, *args, log_once=log_once)

    def support(self, message: str, *args: Any, log_once: bool = False) -> None:
        """Log (message) % (args) at support level"""
        self._log(_level_value["SUPPORT"], "SUPPORT", message, *args, log_once=log_once)

    def user(self, message: str, *args: Any, log_once: bool = False) -> None:
        """Log (message) % (args) at user level"""
        self._log(_level_value["USER"], "USER", message, *args, log_once=log_once)

    def info(self, message: str, *args: Any, log_once: bool = False) -> None:
        """Log (message) % (args) at info level"""
        self._log(_level_value["INFO"], "INFO", message, *args, log_once=log_once)

    def warning(
        self,
        message: str,
        *args: Any,
        log_once: bool = False,
        custom_loc: list | None = None,
        capture: bool = True,
    ) -> None:
        """Log (message) % (args) at warning level"""
        self._log(
            _level_value["WARNING"],
            "WARNING",
            message,
            *args,
            log_once=log_once,
            custom_loc=custom_loc,
            capture=capture,
        )

    def error(self, message: str, *args: Any, log_once: bool = False) -> None:
        """Log (message) % (args) at error level"""
        self._log(_level_value["ERROR"], "ERROR", message, *args, log_once=log_once)

    def critical(self, message: str, *args: Any, log_once: bool = False) -> None:
        """Log (message) % (args) at critical level"""
        self._log(_level_value["CRITICAL"], "CRITICAL", message, *args, log_once=log_once)


def set_logging_level(level: LogValue = DEFAULT_LEVEL) -> None:
    """Set tidy3d console logging level priority.

    Parameters
    ----------
    level : str
        The lowest priority level of logging messages to display. One of ``{'DEBUG', 'SUPPORT',
        'USER', INFO', 'WARNING', 'ERROR', 'CRITICAL'}`` (listed in increasing priority).
    """
    if "console" in log.handlers:
        log.handlers["console"].level = _get_level_int(level)


def set_log_suppression(value: bool) -> None:
    """Control log suppression for repeated messages."""
    log.suppression = value


def set_warn_once(value: bool) -> None:
    """Control whether warnings are only shown once per unique message.

    Parameters
    ----------
    value : bool
        When True, each unique warning message is only shown once per process.
    """
    log.warn_once = value


def get_aware_datetime() -> datetime:
    """Get an aware current local datetime(with local timezone info)"""
    return datetime.now().astimezone()


class _ReplaceUnencodable:
    """Text stream wrapper that writes ``"?"`` for characters the stream cannot encode.

    Python writes to a pipe or a file with the locale encoding. On Windows, this is often a
    legacy code page such as cp1252, which has no character for ``"↑"``. A plain ``write`` then
    raises ``UnicodeEncodeError``. This happens, for example, when a tool or an agent runs a
    Python script and reads its output.
    """

    def __init__(self, stream: IO[str]) -> None:
        self._stream = stream

    def write(self, text: str) -> int:
        try:
            return self._stream.write(text)
        except UnicodeEncodeError:
            encoding = getattr(self._stream, "encoding", None) or "ascii"
            return self._stream.write(text.encode(encoding, errors="replace").decode(encoding))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


class _Console(Console):
    """Rich console whose output never fails on a character that its stream cannot encode.

    ``rich`` looks up its output stream on every write, for example the current ``sys.stdout``.
    This console keeps that lookup and only wraps the stream it returns.
    """

    @property
    def file(self) -> IO[str]:
        return _ReplaceUnencodable(Console.file.__get__(self, type(self)))

    @file.setter
    def file(self, new_file: IO[str]) -> None:
        Console.file.__set__(self, new_file)


def console_symbol(symbol: str, fallback: str, console: Console | None = None) -> str:
    """Return ``symbol`` if the console output can encode it, otherwise ``fallback``.

    Parameters
    ----------
    symbol : str
        Decorative text, such as an arrow.
    fallback : str
        Plain ASCII text to use when the output stream cannot encode ``symbol``.
    console : Console = None
        Console that prints the text. Defaults to the tidy3d logging console.
    """
    if console is None:
        console = get_logging_console()
    try:
        symbol.encode(console.encoding)
    except (UnicodeEncodeError, LookupError):
        return fallback
    return symbol


def set_logging_console(stderr: bool = False) -> None:
    """Set stdout or stderr as console output

    Parameters
    ----------
    stderr : bool
        If False, logs are directed to stdout, otherwise to stderr.
    """
    if "console" in log.handlers:
        previous_level = log.handlers["console"].level
    else:
        previous_level = DEFAULT_LEVEL
    log.handlers["console"] = LogHandler(
        _Console(
            stderr=stderr,
            width=CONSOLE_WIDTH,
            log_path=False,
            get_datetime=get_aware_datetime,
            log_time_format="%X %Z",
        ),
        previous_level,
    )


def set_logging_file(
    fname: PathLike,
    filemode: str = "w",
    level: LogValue = DEFAULT_LEVEL,
    log_path: bool = False,
) -> None:
    """Set a file to write log to, independently from the stdout and stderr
    output chosen using :meth:`set_logging_level`.

    Parameters
    ----------
    fname : PathLike
        Path to file to direct the output to. If empty string, a previously set logging file will
        be closed, if any, but nothing else happens.
    filemode : str
        'w' or 'a', defining if the file should be overwritten or appended.
    level : str
        One of ``{'DEBUG', 'SUPPORT', 'USER', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'}``. This is set
        for the file independently of the console output level set by :meth:`set_logging_level`.
    log_path : bool = False
        Whether to log the path to the file that issued the message.
    """
    if filemode not in "wa":
        raise ValueError("filemode must be either 'w' or 'a'")

    # Unregister the previous file handler before closing it, so later log calls skip it. A log
    # call in another thread that already copied the handlers can still reach the closed file and
    # raise.
    previous = log.handlers.pop("file", None)
    if previous is not None:
        try:
            previous.console.file.close()
        except Exception:  # TODO: catch specific exception
            log.warning("Log file could not be closed")

    if str(fname) == "":
        # Empty string can be passed to just stop previously opened file handler
        return

    try:
        file = open(fname, filemode)
    except Exception:  # TODO: catch specific exception
        log.error(f"File {fname} could not be opened")
        return

    log.handlers["file"] = LogHandler(
        _Console(file=file, force_jupyter=False, log_path=log_path), level
    )


# Initialize Tidy3d's logger
log = Logger()

# Set default logging output
set_logging_console()


def get_logging_console() -> Console:
    """Get console from logging handlers."""
    if "console" not in log.handlers:
        set_logging_console()
    return log.handlers["console"].console


class NoOpProgress:
    """Dummy progress manager that doesn't show any output."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def add_task(self, *args: Any, **kwargs: Any) -> None:
        pass

    def update(self, *args: Any, **kwargs: Any) -> None:
        pass


@contextmanager
def Progress(
    console: Console, show_progress: bool
) -> Generator[RichProgress | NoOpProgress, None, None]:
    """Progress manager that wraps ``rich.Progress`` if ``show_progress`` is ``True``,
    and ``NoOpProgress`` otherwise."""
    if show_progress:
        from rich.progress import Progress

        with Progress(console=console) as progress:
            yield progress
    else:
        with NoOpProgress() as progress:
            yield progress
