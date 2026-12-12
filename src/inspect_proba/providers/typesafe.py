"""Registers ``typesafe/<model>`` with Inspect. The provider itself, in
typesafe_api.py, is imported only when used, so typesafe-sdk is needed only
by people who use Jev."""

from inspect_ai.model import ModelAPI, modelapi


@modelapi(name="typesafe")
def typesafe() -> type[ModelAPI]:
    """The Jev provider (needs ``pip install inspect-proba[typesafe]``)."""
    from inspect_proba.providers.typesafe_api import TypeSafeAPI

    return TypeSafeAPI
