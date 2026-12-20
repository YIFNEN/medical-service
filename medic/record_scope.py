"""Optional structured constraints over independently reviewed patient references."""
from datetime import date
from typing import Annotated, Literal

from pydantic import StringConstraints, model_validator

from .model_base import StrictFrozenModel


Key = Annotated[str, StringConstraints(min_length=1, pattern=r"^\S(?:[\s\S]*\S)?$")]
Side = Literal["left", "right", "bilateral", "midline", "not_applicable"]
UNKNOWN = {"", "unknown", "unreviewed", "not_provided"}


class RecordScope(StrictFrozenModel):
    patient_id: Key | None = None
    anatomy: Key | tuple[Key, ...] | None = None
    laterality: Side | None = None
    episode_id: Key | None = None
    epoch_ids: tuple[Key, ...] = ()
    as_of: date | None = None

    @property
    def sites(self):
        if self.anatomy is None:
            return ()
        sites = (self.anatomy,) if isinstance(self.anatomy, str) else self.anatomy
        return tuple(site.casefold() for site in sites)

    @model_validator(mode="after")
    def explicit_scope(self):
        if self.anatomy is not None and (not self.sites or len(set(self.sites)) != len(self.sites)):
            raise ValueError("anatomical sites must be nonempty and unique")
        keys = (self.patient_id, *self.sites, self.episode_id, *self.epoch_ids)
        if not any((*keys, self.laterality, self.as_of)):
            raise ValueError("record scope needs an explicit constraint")
        if len(set(self.epoch_ids)) != len(self.epoch_ids) or any(
                key and key.casefold() in UNKNOWN for key in keys):
            raise ValueError("scope keys must be known and treatment phases unique")
        return self


class RecordBinding(StrictFrozenModel):
    kind: Literal["fact", "measurement"]
    reference_id: Key
    patient_id: Key | None = None
    anatomy: Key | None = None
    laterality: Side | None = None
    episode_id: Key | None = None
    epoch_id: Key | None = None
    observed_on: date | None = None
    conflicts: tuple[str, ...] = ()


def _day(value, *, dicom=False):
    if not isinstance(value, str) or len(value) != (8 if dicom else 10):
        return None
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        return None
    if value != (parsed.isoformat().replace("-", "") if dicom else parsed.isoformat()):
        return None
    return parsed


def _binding(kind, item, conditions, reviews, case_id):
    from .case_cli import _identity

    fid = item["fact_id"]
    scope = item.get("scope") or {}
    sources = [scope, item, conditions, item.get("metadata") or {}]
    days = set()
    if kind == "fact" and not item.get("event_date_omitted"):
        days.add(_day(scope.get("event_date")))
    if kind == "measurement":
        for source in (conditions, item.get("source_conditions") or {}):
            dates = source.get("dates", ())
            if source.get("source_date_missing") or not isinstance(dates, (list, tuple)) or len(dates) > 1:
                days.add("ambiguous")
            elif dates:
                days.add(_day(dates[0], dicom=True))
    for event in reviews:
        review = event.get("review") or {}
        if review.get("fact_id") != fid:
            continue
        sources.append(review.get("context") or {})
        sources.extend(f["context"] for f in event.get("available_facts", ()) if f["fact_id"] == fid)
        for d in review.get("dates", ()):
            if d.get("precision") == "day" and (d.get("role") == "acquisition" or
                    (d.get("role") == "event" and not item.get("event_date_omitted"))):
                days.add(_day(d.get("value")))
    days.discard(None)
    axes = {}
    conflicts = []
    aliases = {"patient_id": "person_id", "laterality": "side", "anatomy": "anatomical_site"}
    for axis in ("patient_id", "laterality", "anatomy", "episode_id", "epoch_id"):
        parts = [{k: v for k, v in src.items() if k in (axis, aliases.get(axis))} for src in sources]
        if axis == "anatomy":
            parts = [{k: v.casefold() if isinstance(v, str) else v for k, v in part.items()} for part in parts]
        try:
            axes[axis] = getattr(_identity(case_id, *parts), axis)
        except ValueError:
            conflicts.append(axis)
    if any(src.get("case_id") not in (None, case_id) for src in sources):
        conflicts.append("case_id")
    observed = next(iter(days)) if len(days) == 1 and "ambiguous" not in days else None
    return RecordBinding(kind=kind, reference_id=fid, observed_on=observed,
                         conflicts=tuple(conflicts), **axes)


def record_bindings(context, facts, measurements):
    case = context.get("case_context", {})
    reviews = case.get("review_inputs", ())
    case_id = context.get("case_id") or case.get("case_id") or "unspecified"
    inputs = [("fact", f, {}) for f in context.get("fact_details", ()) if f.get("fact_id") in facts]
    inputs.extend(("measurement", m, r.get("conditions") or {}) for r in context.get("imaging_reviews", ())
                  if r.get("review_status") in ("USER_REVIEWED", "EXPERT_REVIEWED")
                  for m in r.get("measurements", ()) if m.get("fact_id") in measurements)
    rows = {}
    for kind, item, conditions in inputs:
        key = kind, item["fact_id"]
        if key in rows:
            rows[key] = RecordBinding(kind=kind, reference_id=key[1], conflicts=("ambiguous_id",))
        else:
            rows[key] = _binding(kind, item, conditions, reviews, case_id)
    return tuple(rows[key] for key in sorted(rows))


def scope_reasons(scope, citations, bindings):
    if scope is None:
        return ()
    rows = {(row.kind, row.reference_id): row for row in bindings}
    constraints = {"patient_id": (scope.patient_id,), "anatomy": scope.sites,
                   "laterality": (scope.laterality,), "episode_id": (scope.episode_id,),
                   "epoch_id": scope.epoch_ids}
    reasons = []
    for kind in ("fact", "measurement"):
        for fid in sorted(getattr(citations, kind + "_ids")):
            row = rows.get((kind, fid))
            prefix = f"{kind}:{fid}:"
            if row is None:
                reasons.append("missing_scope:" + prefix + "metadata")
                continue
            reasons.extend("scope_conflict:" + prefix + axis for axis in row.conflicts)
            for axis, expected in constraints.items():
                if not expected or expected[0] is None or axis in row.conflicts:
                    continue
                actual = getattr(row, axis)
                if actual is None:
                    reasons.append("missing_scope:" + prefix + axis)
                elif (actual.casefold() if axis == "anatomy" else actual) not in expected:
                    reasons.append("scope_conflict:" + prefix + axis)
            if scope.as_of:
                if row.observed_on is None:
                    reasons.append("missing_scope:" + prefix + "as_of")
                elif row.observed_on > scope.as_of:
                    reasons.append("scope_conflict:" + prefix + "as_of")
    return tuple(reasons)
