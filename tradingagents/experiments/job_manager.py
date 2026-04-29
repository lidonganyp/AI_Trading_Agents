from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from uuid import uuid4


@dataclass(frozen=True)
class CompareJobStatus:
    job_id: str
    state: str
    output_dir: str
    created_at_utc: str
    updated_at_utc: str
    error: str | None = None
    result_path: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class CompareJobInfo:
    job_id: str
    job_dir: str
    status: CompareJobStatus


class CompareJobManager:
    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def submit(self, spec: dict) -> CompareJobInfo:
        job_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
        job_dir = self.root_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        spec_path = job_dir / "spec.json"
        spec_path.write_text(json.dumps(spec, indent=2, sort_keys=True), encoding="utf-8")

        status = CompareJobStatus(
            job_id=job_id,
            state="queued",
            output_dir=str(job_dir.resolve()),
            created_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            updated_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        self._write_status(job_dir, status)

        log_path = job_dir / "runner.log"
        with log_path.open("a", encoding="utf-8") as log_file:
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "cli.main",
                    "compare-modes-runner",
                    "--job-dir",
                    str(job_dir),
                ],
                stdout=log_file,
                stderr=log_file,
                start_new_session=True,
                cwd=str(self.root_dir.parent),
            )

        return CompareJobInfo(job_id=job_id, job_dir=str(job_dir), status=status)

    def load_status(self, job_id: str) -> CompareJobStatus:
        job_dir = self.root_dir / job_id
        status_path = job_dir / "status.json"
        payload = json.loads(status_path.read_text(encoding="utf-8"))
        return CompareJobStatus(**payload)

    def update_status(
        self,
        job_dir: str | Path,
        *,
        state: str,
        error: str | None = None,
        result_path: str | None = None,
    ) -> CompareJobStatus:
        job_dir = Path(job_dir)
        previous = self._read_status(job_dir)
        status = CompareJobStatus(
            job_id=previous.job_id,
            state=state,
            output_dir=previous.output_dir,
            created_at_utc=previous.created_at_utc,
            updated_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            error=error,
            result_path=result_path,
        )
        self._write_status(job_dir, status)
        return status

    def _read_status(self, job_dir: Path) -> CompareJobStatus:
        return CompareJobStatus(**json.loads((job_dir / "status.json").read_text(encoding="utf-8")))

    def _write_status(self, job_dir: Path, status: CompareJobStatus) -> None:
        (job_dir / "status.json").write_text(
            json.dumps(status.to_dict(), indent=2, sort_keys=True),
            encoding="utf-8",
        )
