import asyncio
import sys

if sys.platform == "win32":
    # asyncpg's connection termination races with asyncio's ProactorEventLoop
    # on Windows when many async tests share one event loop/connection pool,
    # producing spurious "Event loop is closed" failures unrelated to the
    # code under test. The selector loop does not have this issue.
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
