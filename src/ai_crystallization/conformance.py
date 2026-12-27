"""Does a crystal's answer really match the route's output schema?

`isinstance` alone is not enough: `model_construct` and plain attribute assignment both
yield instances whose values were never validated. The answer is only checked, never
converted or replaced.
"""

from __future__ import annotations

import functools
from typing import Any

from pydantic import BaseModel, ConfigDict, RootModel


@functools.cache
def _by_field_name(schema: type[BaseModel]) -> type[BaseModel]:
    """`schema` accepting field names, so aliased fields can be checked from an instance."""

    class ByFieldName(schema):  # type: ignore[valid-type, misc]
        model_config = ConfigDict(populate_by_name=True)

    return ByFieldName


def _validate_values(value: Any) -> None:
    """Strictly validate the set fields of every model in `value`, or raise."""
    if isinstance(value, BaseModel):
        fields = {k: v for k, v in vars(value).items() if k in value.model_fields_set}
        fields |= value.model_extra or {}
        if isinstance(value, RootModel):
            type(value).model_validate(value.root, strict=True)
        else:
            _by_field_name(type(value)).model_validate(fields, strict=True)
        value = fields
    if isinstance(value, dict):
        value = [*value.keys(), *value.values()]
    if isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            _validate_values(item)


def conforms(answer: object, schema: type[BaseModel]) -> bool:
    """True when `answer` is a `schema` instance whose values match it without coercion.

    Validators run a second time here, so they must accept their own output.
    """
    if not isinstance(answer, schema):
        return False
    try:
        # Catches a plain dict where a nested model belongs, which validation would convert.
        answer.model_dump(warnings="error", exclude_unset=True)
        _validate_values(answer)
    except Exception:
        return False
    return True
