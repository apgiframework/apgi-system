# Logging Configuration

How to configure and use logging in the APGI Framework. This is the only logging guide.

## Contents

1. [Quick start](#quick-start)
2. [Which module to use](#which-module-to-use)
3. [Configuration](#configuration)
4. [Writing log messages](#writing-log-messages)
5. [Log files and rotation](#log-files-and-rotation)
6. [Setups for development, production and tests](#setups-for-development-production-and-tests)
7. [Sensitive data](#sensitive-data)
8. [Performance](#performance)
9. [Forwarding logs to other systems](#forwarding-logs-to-other-systems)
10. [Troubleshooting](#troubleshooting)

## Quick start

```python
from apgi_framework.logging.standardized_logging import get_logger, setup_logging

setup_logging(log_level="INFO", log_dir="logs")  # once, before the first get_logger call

logger = get_logger(__name__)
logger.info("Session started", session_id="S001", n_trials=200)
```

Loggers are cached by name. A logger keeps the settings that were in force when it was first created, so call `setup_logging` before `get_logger`.

## Which module to use

| Module | Use it for |
| --- | --- |
| `apgi_framework.logging.standardized_logging` | New code: context fields, correlation IDs, rotating files |
| `apgi_framework.logging.centralized_logging` | Standard `logging` loggers with one shared format. The CLI uses it |
| `apgi_framework.logging.structured_logging` | Structured log records |
| `apgi_framework.logging.audit_logger` | Audit trail |
| `apgi_framework.logging.error_telemetry` | Error telemetry |
| `api/logging_config.py` | The REST API. Reads `config/logging.yaml` if that file exists |

## Configuration

### Levels

| Level | Value | Use it for |
| --- | --- | --- |
| `DEBUG` | 10 | Diagnostic detail |
| `INFO` | 20 | Normal progress |
| `WARNING` | 30 | Something unexpected; the program continues |
| `ERROR` | 40 | An operation failed |
| `CRITICAL` | 50 | The program may be unable to continue |

### In code: standardized logging

`setup_logging` accepts three options:

| Option | Default | Effect |
| --- | --- | --- |
| `log_level` | `"INFO"` | Default level for new loggers |
| `log_dir` | `None` | Directory for log files; with `None`, no files are written |
| `enable_structured` | `False` | One JSON object per line instead of text |

To also turn the console off, call the manager directly:

```python
from apgi_framework.logging.standardized_logging import LoggingManager

LoggingManager.configure_global_logging(
    log_level="INFO",
    log_dir="logs",
    enable_structured=True,
    enable_console=False,
)
```

### In code: centralized logging

```python
from apgi_framework.logging.centralized_logging import APGILogManager

APGILogManager.setup_logging(level="DEBUG", log_file="logs/apgi.log")
logger = APGILogManager.get_logger(__name__)
```

### On the command line

```bash
python -m apgi_framework.cli --log-level DEBUG run-test primary
```

### Environment variables

| Variable | Effect |
| --- | --- |
| `APGI_LOG_LEVEL` | Sets `logging.level` in the framework configuration (`apgi_framework/config/manager.py`) |
| `APGI_LOG_DIR` | Sets `logging.log_directory` in the same configuration |
| `APGI_DEBUG` | Sets the configuration's `debug` flag. Keep it `false` in production |

These variables change the configuration object. They do not reconfigure loggers by themselves, so pass the values on:

```python
import os

from apgi_framework.logging.standardized_logging import setup_logging

setup_logging(
    log_level=os.getenv("APGI_LOG_LEVEL", "INFO"),
    log_dir=os.getenv("APGI_LOG_DIR"),
)
```

### With a standard `logging` configuration

Modules that use Python's own `logging` also accept a `dictConfig`:

```python
import logging.config

logging.config.dictConfig(
    {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "standard": {"format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"}
        },
        "handlers": {
            "console": {"class": "logging.StreamHandler", "formatter": "standard"},
            "errors": {
                "class": "logging.handlers.RotatingFileHandler",
                "formatter": "standard",
                "level": "ERROR",
                "filename": "apgi_errors.log",
                "maxBytes": 10485760,
                "backupCount": 3,
            },
        },
        "loggers": {
            "apgi_framework": {
                "level": "INFO",
                "handlers": ["console", "errors"],
                "propagate": False,
            }
        },
    }
)
```

The framework does not look for a `logging.conf` or `logging_config.json` file. Load such a file yourself.

## Writing log messages

### Add context as keyword arguments

A logger from `standardized_logging` takes context fields directly. It does not accept the standard `extra=` or `exc_info=` arguments for this purpose.

```python
logger.info("Trial finished", trial=3, participant_id="P001")
logger.warning("Parameter outside its typical range", name="threshold", value=1.2)
```

### Log exceptions with their traceback

```python
try:
    result = run_analysis()
except ValueError as error:
    logger.error("Analysis failed", exception=error, analysis="ignition")
    raise
```

A standard `logging` logger, including one from `centralized_logging`, uses `logger.exception("Analysis failed")` instead.

### Group related messages

Every message inside the scope carries the same correlation ID:

```python
from apgi_framework.logging.standardized_logging import CorrelationContext

with CorrelationContext.correlation_scope():
    logger.info("Request received")
    logger.info("Request finished")
```

### Good practice

- Choose the level by what the reader must do. A button click is not an error, and `x = 5` is not `INFO`.
- Name the thing that failed: `"Failed to load configuration", path=path` is better than `"Failed"`.
- Log expected failures as warnings and re-raise unexpected ones.
- Log the duration of slow operations, so that you can find them later.

## Log files and rotation

| File | Written by |
| --- | --- |
| `<log_dir>/<logger name>.log`, with dots replaced by underscores | `standardized_logging`, when `log_dir` is set |
| `results/apgi_framework.log` | The CLI and `MainApplicationController` |
| `logs/audit/` | `audit_logger` |
| `logs/telemetry/` | `error_telemetry` |

Files from `standardized_logging` rotate at 10 MB and keep five backups. For daily rotation, add a handler to a standard logger:

```python
import logging
from logging.handlers import TimedRotatingFileHandler

handler = TimedRotatingFileHandler("apgi.log", when="midnight", backupCount=30)
logging.getLogger("apgi_framework").addHandler(handler)
```

## Setups for development, production and tests

```python
from apgi_framework.logging.standardized_logging import LoggingManager

# Development: everything on the console, no files
LoggingManager.configure_global_logging(log_level="DEBUG")

# Production: JSON files, quiet console
LoggingManager.configure_global_logging(
    log_level="INFO", log_dir="logs", enable_structured=True, enable_console=False
)

# Tests: everything in files
LoggingManager.configure_global_logging(
    log_level="DEBUG", log_dir="logs/tests", enable_console=False
)
```

## Sensitive data

Do not log passwords, tokens, API keys or data that identifies a participant. As a safety net, a filter can drop records that mention such fields:

```python
import logging


class SensitiveDataFilter(logging.Filter):
    """Replace a message that mentions a sensitive field."""

    WORDS = ("password", "token", "api_key", "secret")

    def filter(self, record: logging.LogRecord) -> bool:
        if any(word in record.getMessage().lower() for word in self.WORDS):
            record.msg, record.args = "[REDACTED: message mentioned a sensitive field]", ()
        return True


for handler in logging.getLogger().handlers:
    handler.addFilter(SensitiveDataFilter())
```

Attach the filter to handlers. A filter on a logger does not see records from its child loggers.

## Performance

Raise the level first: `DEBUG` in a simulation loop is the usual cause of slow runs. If file writes are still the bottleneck, move them to a background thread:

```python
import logging
import queue
from logging.handlers import QueueHandler, QueueListener

log_queue: queue.Queue = queue.Queue()
listener = QueueListener(log_queue, logging.FileHandler("apgi.log"))
logging.getLogger("apgi_framework").addHandler(QueueHandler(log_queue))
listener.start()
# ... run ...
listener.stop()
```

## Forwarding logs to other systems

With `enable_structured=True`, each line of a log file is one JSON object, which collectors such as Logstash can read without a custom parser. The framework has no built-in integration with an external service. To send alerts, add your own handler:

```python
import logging


class AlertHandler(logging.Handler):
    """Pass errors to your own alerting function."""

    def emit(self, record: logging.LogRecord) -> None:
        if record.levelno >= logging.ERROR:
            send_alert(self.format(record))  # provide send_alert yourself
```

To read text logs from the shell:

```bash
tail -f results/apgi_framework.log | grep -E "ERROR|WARNING"
```

## Troubleshooting

| Symptom | Check |
| --- | --- |
| No output | The level, and whether `enable_console` is off |
| No log file | That `log_dir` was set before the first `get_logger` call, and that the directory is writable |
| New settings have no effect | The logger was created earlier and is cached |
| Files grow too large | The level, and that a rotating handler is in use |

To see which loggers exist and what they do:

```python
import logging

for name in sorted(logging.Logger.manager.loggerDict):
    logger = logging.getLogger(name)
    if logger.handlers:
        print(name, logging.getLevelName(logger.level), logger.handlers)
```

To debug one part of the framework, raise the level of its logger only:

```python
import logging

logging.getLogger("apgi_framework.analysis").setLevel(logging.DEBUG)
```
