"""Placeholder for the real pygid package.

mlgidfly.mlgid_prod/pygid_utils/user_extensions.lisa only need `pygid` to
be importable at module level - every actual use (ExpParams, CoordMaps,
Conversion, NexusFile, SampleMetadata, ExpMetadata, calc_rots) is inside
function bodies that this test suite's tests either don't reach or
monkeypatch around. Each name here just raises if ever actually called,
so a test that reaches one unexpectedly fails loudly instead of silently
using fake data.
"""


def _unstubbed(name):
    def raiser(*args, **kwargs):
        raise NotImplementedError(f"stub pygid.{name} - monkeypatch it in tests")
    return raiser


class ExpParams:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("stub pygid.ExpParams - monkeypatch it in tests")


class CoordMaps:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("stub pygid.CoordMaps - monkeypatch it in tests")


class Conversion:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("stub pygid.Conversion - monkeypatch it in tests")


class NexusFile:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("stub pygid.NexusFile - monkeypatch it in tests")


class SampleMetadata:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("stub pygid.SampleMetadata - monkeypatch it in tests")


class ExpMetadata:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("stub pygid.ExpMetadata - monkeypatch it in tests")


calc_rots = _unstubbed("calc_rots")
