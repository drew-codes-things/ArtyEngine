from .remote import is_remote_name
from .store import ModelNotFound, parse_name

SETTING = "model_aliases"


def listed_name(setting_part: str, name) -> str:
    if not isinstance(name, str) or not name:
        raise ValueError(f"{SETTING}: {setting_part} {name!r} must be a model name")
    if is_remote_name(name):
        raise ValueError(f"{SETTING}: {name} is a remote model; only installed models take an old name")
    try:
        return parse_name(name).display
    except ModelNotFound as error:
        raise ValueError(f"{SETTING}: {setting_part} {name!r} is not a model name ({error})") from error


def alias_targets(aliases) -> dict[str, str]:
    if not isinstance(aliases, dict):
        raise ValueError(f"{SETTING} must be an object of old model name to the name the model has now")
    targets = {}
    for old, new in aliases.items():
        old_display, new_display = listed_name("old name", old), listed_name("new name", new)
        if old_display == new_display:
            raise ValueError(f"{SETTING}: {old} names itself")
        targets[old_display] = new_display
    chained = sorted(new for new in targets.values() if new in targets)
    if chained:
        raise ValueError(f"{SETTING}: {', '.join(chained)} is both an old name and a new one; a chain of old names is "
                         "not followed, so name the newest model directly")
    return targets
