"""Errors raised by the additive cipher facade.

Every facade error descends from :class:`CryptoFacadeError`, so callers can
catch one type. Errors raised by the underlying implementations are not
wrapped: they propagate unchanged (P2 keeps existing behaviour visible).
"""

from __future__ import annotations


class CryptoFacadeError(RuntimeError):
    """Base class for every cipher-facade error."""


class UnknownSchemeError(CryptoFacadeError):
    """The requested scheme identifier is not known to the registry."""


class SchemeUnavailableError(CryptoFacadeError):
    """The scheme is known but is not implemented in this build."""


class MissingKeyError(CryptoFacadeError, ValueError):
    """No usable key was supplied. The facade never falls back to an unkeyed path."""


class InvalidKeyError(CryptoFacadeError, TypeError):
    """The key is neither ``str`` nor ``bytes``/``bytearray``."""


class UnsupportedInputError(CryptoFacadeError, ValueError):
    """The image array violates the scheme's input contract."""


class MetadataError(CryptoFacadeError, ValueError):
    """Ciphertext metadata is missing, inconsistent or contradicted by the caller."""
