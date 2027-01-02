"""Read-only compatibility for reviewed experiment snapshots.

Each pair fingerprints the entire sorted path -> SHA-256 map before and after
each change. Both sides are pinned: a different dependency or an edited collector
requires a new review. Never use this comparison to resume collection.
"""

from hashlib import sha256
import json


_MIGRATIONS = {
    # The historical B panel now explicitly disables the early A/K filter.
    "894f0ae624996b1765ea2962ba614895f18fa64384ae92409b9f48e804b4531b":
        "3c12cd0a9501c0e124ed9ae46596affda19d4943dda20255c7eb50074c43d458",
    # The third-round collector explicitly selects V1.6 A after B2.1 became the default.
    "2f8028d8cbc19ef1964a816b8d3da82000e1c654b1177b978b6886726f003686":
        "8619658e558300a51178a424e778897f67eb8b6d9645c03d0b70ea3e33c64ba9",
    # V1.5 vs Win7
    "26ce22f39f6161e49f097710a425a6408f3e8d75e7299c914cabb9d0793523ec":
        "1c249cdf60c61a22ff181a9762ff37e5ff9f4e037e1c3c85ee6148f90287a81d",
    # V1.6 defence panel
    "f35523692e9f3f7483006c0531904a250f43132b5bc34cef550d335a6950966a":
        "758b247b771c50d7090c8c098ea28f2e686e1c9ca56512c5f5417ef81e3ebef9",
    # V1.6 exact-one baseline
    "733a75053a8a8ae519e62838bbca604a0e506aa1ad59dc8bbc1eda3b239e21dd":
        "091ac24d6dcd5f2efdaeea477b37b0e0579831055f444226d633d6b912de0038",
}

# The V1.6 A panel and E06 D both disable the new discard rule.
_V16_A = "38c15b39847c4823c27a644d4181e804311c1e7ef40a8002ce986cf749666038"
_V16_A_SOURCES = {
    "6f4db8d61e39698a15e63a8d3060dd63c2bd3ba38d07d229cfc9aeaf0f96bca7",
    "2f8028d8cbc19ef1964a816b8d3da82000e1c654b1177b978b6886726f003686",
    "8619658e558300a51178a424e778897f67eb8b6d9645c03d0b70ea3e33c64ba9",
}


# E05 moved unchanged. The panel collectors only changed their imports.
_PANEL_MOVES = {
    "4d7139269f662bf07335fc5fd680fa762790052d25f7fab442e5ef96f6513869":
        "1c249cdf60c61a22ff181a9762ff37e5ff9f4e037e1c3c85ee6148f90287a81d",
    "993480034977ddab5450916de9374113bdcc52e6b3ac6213d27250adf48f0b86":
        "758b247b771c50d7090c8c098ea28f2e686e1c9ca56512c5f5417ef81e3ebef9",
    "bfcb1fc385eb07364a5a27a9667defba245f4eb2ba96bb924f4797c710974095":
        "02fc0998688dcff021fb2b5d169b631f258febd97020e6de9854e88560fb4912",
}


def _fingerprint(files):
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


def matches_snapshot(saved, current):
    """Check a JSON configuration for analysis, including all non-file fields."""
    if saved == current:
        return True
    if not isinstance(saved, dict) or "sha256" not in saved:
        return False
    settings = saved.copy()
    files = settings.pop("sha256")
    expected = current.copy()
    sources = expected.pop("sha256")
    if settings != expected:
        return False
    old, new = _fingerprint(files), _fingerprint(sources)
    previous = _PANEL_MOVES.get(new)
    if previous is not None and (old == previous or _MIGRATIONS.get(old) == previous):
        return True
    return (_MIGRATIONS.get(old) == new
            or (old in _V16_A_SOURCES and new == _V16_A))
