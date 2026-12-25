"""Run recursive code on input that is nested very deeply."""

import sys
import threading
from collections.abc import Callable

# Enough for expressions and `elif` chains of about 5,000 levels, close to
# what Python's own parser accepts. The stack is only reserved, not used.
# On Windows it has to be smaller than 256 MB.
_RECURSION_LIMIT = 20_000
_STACK_SIZE = 128 * 1024 * 1024

# The two settings are global
_lock = threading.Lock()


def with_deep_stack[T](function: Callable[[], T]) -> T:
    """
    Call `function` in a thread that has a large stack, and wait for it.

    Raises RecursionError if that isn't enough either.
    """
    results: list[T] = []
    errors: list[BaseException] = []

    def run() -> None:
        try:
            results.append(function())
        except BaseException as error:  # noqa: BLE001 - raised by the caller
            errors.append(error)

    with _lock:
        recursion_limit = sys.getrecursionlimit()
        stack_size = threading.stack_size(_STACK_SIZE)
        sys.setrecursionlimit(max(recursion_limit, _RECURSION_LIMIT))
        try:
            thread = threading.Thread(target=run)
            thread.start()
            thread.join()
        finally:
            sys.setrecursionlimit(recursion_limit)
            threading.stack_size(stack_size)

    if errors:
        if isinstance(errors[0], RecursionError):
            raise RecursionError("the code is nested too deeply to check") from None
        raise errors[0]
    return results[0]
