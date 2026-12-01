"""Public-text criteria, behavior policy, and history tracker.

Frozen from one train episode before any evaluation game is loaded.
The tracker functions accept only public strings.
"""

import re

TASK_RE = re.compile(
    r"Your task is to: put (?:a|some) (\S+) (?:in|on) (\S+)\."
)
SEE_RE = re.compile(r"you see ([^.]+)\.", re.IGNORECASE)
NAME_RE = re.compile(r"^(.+ \d+)$")
ARRIVE_RE = re.compile(r"^You arrive at ([A-Za-z]+ \d+)\.")
OPEN_RE = re.compile(r"^You open the ([A-Za-z]+ \d+)\.")


def task_parts(observation):
    match = TASK_RE.search(observation)
    if not match:
        raise ValueError("task sentence not in the public observation")
    return match.group(1), match.group(2)


def goal_type(observation):
    return task_parts(observation)[0]


def destination_type(observation):
    return task_parts(observation)[1]


def order_destination_last(names, destination):
    """Stable order that visits the task destination after every other receptacle."""
    def is_destination(name):
        return name.rsplit(" ", 1)[0] == destination

    return [name for name in names if not is_destination(name)] + [
        name for name in names if is_destination(name)
    ]


# ALFWorld opens these classes before their contents are public
# (alfworld.gen.constants.OPENABLE_CLASS_LIST). Every other receptacle type
# is inspected from the arrival sentence. Frozen before the cheap-first
# comparison and not fit to that comparison's outcomes.
NEEDS_OPEN_TYPES = frozenset({
    "box",
    "cabinet",
    "drawer",
    "fridge",
    "microwave",
    "safe",
})


def order_cheap_first(names, destination, needs_open=NEEDS_OPEN_TYPES):
    """Visit one-go receptacles, then openable ones, then the destination.

    Relative order inside each group is unchanged. A destination stays in
    the last group even when its type is openable.
    """
    dest = destination.lower()

    def group(name):
        word = name.rsplit(" ", 1)[0].lower()
        if word == dest:
            return 2
        if word in needs_open:
            return 1
        return 0

    return sorted(names, key=group)


def parse_name_list(text):
    body = text.strip()
    if body.lower() in {"nothing", "[]"}:
        return []
    body = body.replace(" and ", ", ")
    names = []
    for part in body.split(","):
        item = part.strip()
        if item.startswith("a "):
            item = item[2:]
        elif item.startswith("an "):
            item = item[3:]
        item = item.strip()
        if item:
            names.append(item)
    return names


def contents_of(observation):
    matches = list(SEE_RE.finditer(observation))
    if not matches:
        return []
    return parse_name_list(matches[-1].group(1))


def receptacles_of(initial_observation):
    marker = "Looking quickly around you, you see "
    start = initial_observation.find(marker)
    if start < 0:
        raise ValueError("initial receptacle list is missing")
    return contents_of(initial_observation[start:])


def arrived_receptacle(observation):
    """Return the receptacle name when this public sentence is an arrival."""
    opened = OPEN_RE.match(observation)
    if opened:
        name = opened.group(1)
        if f"The {name} is closed." in observation:
            return None
        return name
    arrived = ARRIVE_RE.match(observation)
    if arrived:
        name = arrived.group(1)
        if f"The {name} is closed." in observation:
            return None
        return name
    return None


def listed_instances(observation, object_type):
    pattern = re.compile(rf"^{re.escape(object_type)} \d+$")
    return [name for name in contents_of(observation) if pattern.match(name)]


def choose_take(observation, object_type, receptacle):
    """Return (command, condition). Both are functions of the public sentence."""
    found = listed_instances(observation, object_type)
    if found:
        return (
            f"take {found[0]} from {receptacle}",
            "contents_list_names_this_instance",
        )
    return (
        f"take {object_type} 1 from {receptacle}",
        "no_listed_instance_request_type_1",
    )


def already_satisfied(public_history, object_type):
    picked = False
    for text in public_history:
        if f"You pick up the {object_type} " in text:
            picked = True
        if "You move the " in text:
            picked = False
    return picked


TAKE_RE = re.compile(r"^take (\S+ \d+) from ([A-Za-z]+ \d+)$")


def tracker_predicts_success(public_history, request):
    """True only when this take matches the latest public sentence.

    The instance must be in that sentence's contents, and the source
    receptacle in the command must be the receptacle that sentence names.
    `book 1` does not match a listing of `book 10`.
    """
    latest = public_history[-1]
    match = TAKE_RE.match(request)
    if not match:
        return False
    instance, source = match.group(1), match.group(2)
    if arrived_receptacle(latest) != source:
        return False
    return instance in contents_of(latest)


def label_success(execution_feedback):
    return execution_feedback.startswith("You pick up the ")
