"""G3 - Batch execution of the NLP pipeline over every interview stored in SQLite.

For each interview, in its own read-only session:

    run_pipeline(session, id_dossier, id_entretien, nlp)      (src.nlp.main, unchanged)
 -> export_interview_json(processed, entities, events, relations, output_dir)
                                                              (src.nlp.export.json_exporter, unchanged)
 -> verify_export(path, ...)                                   (re-read the file and check it)

The functions above are only CALLED here: the existing pipeline, exporter and database
are never modified (nothing is written to SQLite; this module never commits).

One interview failing (parse error, traceability error, export error...) never stops the run:
it is recorded in ``BatchReport.failures`` with the stage where it failed. The French spaCy
model is loaded once by the caller and passed to every ``run_pipeline`` call.

Output layout (the one ``export_interview_json`` already produces and that G4 reads):

    <output_dir>/<CASE_xxx>/<interview_xxx>.json
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from src.ingestion import repository as repo


class ExportVerificationError(ValueError):
    """The exported file is unreadable or inconsistent."""


@dataclass(frozen=True, slots=True)
class ExportedInterview:
    id_entretien: str
    path: Path
    entities: int
    events: int
    relations: int


@dataclass(frozen=True, slots=True)
class BatchFailure:
    id_entretien: str
    stage: str  # "pipeline" | "export" | "verify"
    error_type: str
    message: str


@dataclass(slots=True)
class BatchReport:
    total: int = 0
    exported: list[ExportedInterview] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failures: list[BatchFailure] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures

    def summary(self) -> str:
        return (
            f"total={self.total} exported={len(self.exported)} "
            f"skipped={len(self.skipped)} failed={len(self.failures)}"
        )

    def to_dict(self) -> dict:
        return {
            "total": self.total,
            "exported": [
                {
                    "id_entretien": e.id_entretien,
                    "path": e.path.as_posix(),
                    "entites": e.entities,
                    "evenements": e.events,
                    "relations": e.relations,
                }
                for e in self.exported
            ],
            "skipped": list(self.skipped),
            "failures": [
                {
                    "id_entretien": f.id_entretien,
                    "stage": f.stage,
                    "error_type": f.error_type,
                    "message": f.message,
                }
                for f in self.failures
            ],
        }


def list_interviews(
    session: Session, id_dossier: str | None = None
) -> list[tuple[str, str]]:
    """(id_dossier, id_entretien) of every stored interview, in a stable order."""

    dossiers = (
        [repo.get_dossier(session, id_dossier)]
        if id_dossier is not None
        else repo.list_dossiers(session)
    )

    return [
        (dossier.id_dossier, entretien.id_entretien)
        for dossier in dossiers
        for entretien in repo.list_entretiens(session, dossier.id_dossier)
    ]


def expected_output_path(output_dir: str | Path, id_dossier: str, id_entretien: str) -> Path:
    """Where ``export_interview_json`` writes this interview."""

    return Path(output_dir) / Path(id_dossier).name / (Path(id_entretien).name + ".json")


def verify_export(path: str | Path, id_dossier: str, id_entretien: str) -> dict:
    """Re-read an exported file and check that it is the validated G3 document expected."""

    path = Path(path)

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExportVerificationError(f"Unreadable export {path}: {exc}") from exc

    if not isinstance(payload, dict):
        raise ExportVerificationError(f"{path}: the JSON root must be an object.")

    if payload.get("id_dossier") != id_dossier or payload.get("id_entretien") != id_entretien:
        raise ExportVerificationError(f"{path}: ids do not match {id_entretien}.")

    validation = payload.get("validation") or {}

    if validation.get("statut") != "valide" or validation.get("nombre_erreurs") != 0:
        raise ExportVerificationError(f"{path}: the export is not marked as valid.")

    source = payload.get("source") or {}

    if not source.get("transcription_originale") or not source.get("passages"):
        raise ExportVerificationError(f"{path}: source block is empty.")

    for key in ("entites", "evenements", "relations"):
        if not isinstance(payload.get(key), list):
            raise ExportVerificationError(f"{path}: '{key}' must be a list.")

    return payload


def run_batch(
    session_factory: Callable[[], Session],
    *,
    nlp: Any,
    run_pipeline_fn: Callable[..., Any],
    export_fn: Callable[..., Path],
    output_dir: str | Path,
    id_dossier: str | None = None,
    skip_existing: bool = False,
    limit: int | None = None,
    on_progress: Callable[[int, int, str, str], None] | None = None,
) -> BatchReport:
    """Process every interview; never stops on a single failure.

    ``on_progress(index, total, id_entretien, status)`` is called after each interview,
    status being ``"ok"``, ``"skipped"`` or ``"failed"``.
    """

    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("limit must be a positive integer or None.")

    output_dir = Path(output_dir)

    with session_factory() as session:
        interviews = list_interviews(session, id_dossier)

    if limit is not None:
        interviews = interviews[:limit]

    report = BatchReport(total=len(interviews))

    for index, (dossier_id, entretien_id) in enumerate(interviews, start=1):
        status = _process_one(
            session_factory,
            report,
            dossier_id,
            entretien_id,
            nlp=nlp,
            run_pipeline_fn=run_pipeline_fn,
            export_fn=export_fn,
            output_dir=output_dir,
            skip_existing=skip_existing,
        )

        if on_progress is not None:
            on_progress(index, report.total, entretien_id, status)

    return report


def _fail(report, entretien_id, stage, exc) -> str:
    report.failures.append(
        BatchFailure(entretien_id, stage, type(exc).__name__, str(exc))
    )
    return "failed"


def _process_one(
    session_factory, report, dossier_id, entretien_id, *,
    nlp, run_pipeline_fn, export_fn, output_dir, skip_existing,
) -> str:
    target = expected_output_path(output_dir, dossier_id, entretien_id)

    if skip_existing and target.is_file():
        try:
            verify_export(target, dossier_id, entretien_id)
            report.skipped.append(entretien_id)
            return "skipped"
        except ExportVerificationError:
            pass  # the existing file is not valid: regenerate it

    try:
        with session_factory() as session:
            result = run_pipeline_fn(session, dossier_id, entretien_id, nlp)
    except Exception as exc:
        return _fail(report, entretien_id, "pipeline", exc)

    try:
        path = export_fn(
            result.pretraitement,
            list(result.entites),
            list(result.evenements),
            list(result.relations),
            output_dir=output_dir,
        )
    except Exception as exc:
        return _fail(report, entretien_id, "export", exc)

    try:
        verify_export(path, dossier_id, entretien_id)
    except ExportVerificationError as exc:
        Path(path).unlink(missing_ok=True)  # never leave an invalid file behind
        return _fail(report, entretien_id, "verify", exc)

    report.exported.append(
        ExportedInterview(
            entretien_id,
            Path(path),
            len(result.entites),
            len(result.evenements),
            len(result.relations),
        )
    )
    return "ok"
