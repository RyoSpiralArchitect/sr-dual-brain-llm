"""Private, write-once checkpoints for a live queue benchmark."""
import json
import os
from pathlib import Path
import tempfile


class QueueRunEvidence:
    def __init__(self, output):
        if (output / "journal.json").exists():
            raise FileExistsError("The output already contains a queue journal")
        self.path = output / "checkpoints"
        self.path.mkdir(mode=0o700)
        self.failed = False

    def write(self, filename, record):
        if self.failed:
            raise OSError("A queue checkpoint failed earlier in this run")
        try:
            # Link a flushed, complete file without replacing an existing record.
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path,
                                             prefix=".pending-", delete=False) as stream:
                pending = Path(stream.name)
                try:
                    json.dump(record, stream, ensure_ascii=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                    os.link(pending, self.path / filename)
                finally:
                    pending.unlink()
            directory = os.open(self.path, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        except Exception:
            # A swallowed provider exception must never allow another unlogged request.
            self.failed = True
            raise
