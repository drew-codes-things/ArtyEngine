import hmac
import ipaddress
import logging
import os

from .remote import OTHERS_CAN_READ

log = logging.getLogger("arty-engine.callers")

KEY_SCHEME = "bearer"


def named_networks(callers) -> list:
    if not isinstance(callers, list) or not all(isinstance(caller, str) for caller in callers):
        raise ValueError("voice_callers must be a list of addresses or networks")
    try:
        return [ipaddress.ip_network(caller) for caller in callers]
    except ValueError as error:
        raise ValueError(f"voice_callers must be a list of addresses or networks: {error}") from error


def caller_address(address: str):
    parsed = ipaddress.ip_address(address.partition("%")[0])
    return getattr(parsed, "ipv4_mapped", None) or parsed


class VoiceCallers:
    def __init__(self, callers: list, owner_key_file: str):
        self.networks = named_networks(callers)
        self.owner_key_file = owner_key_file

    def allow(self, address: str, through_a_proxy: bool, authorization: str | None) -> bool:
        return (not through_a_proxy and self._names(address)) or self._is_owner(authorization)

    def _names(self, address: str) -> bool:
        return any(caller_address(address) in network for network in self.networks)

    def _is_owner(self, authorization: str | None) -> bool:
        scheme, _, given = (authorization or "").partition(" ")
        if not self.owner_key_file or scheme.lower() != KEY_SCHEME or not given.strip():
            return False
        key = self._owner_key()
        return bool(key) and hmac.compare_digest(given.strip().encode(), key.encode())

    def _owner_key(self) -> str:
        try:
            if os.stat(self.owner_key_file).st_mode & OTHERS_CAN_READ:
                log.warning("other users can read %s, so its key counts for nobody; run chmod 600 on it", self.owner_key_file)
                return ""
            with open(self.owner_key_file) as handle:
                return handle.read().strip()
        except (OSError, ValueError) as error:
            log.warning("couldn't read the owner's key in %s: %s", self.owner_key_file, error)
            return ""
