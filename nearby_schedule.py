def add_nearby_targets(schedule, replacements):
    updated = list(schedule)
    changed = set()
    for step, slot, view in replacements:
        if not (0 <= step < len(schedule) and slot in (2, 3) and step not in changed):
            raise ValueError(f"Invalid nearby-view replacement {step, slot, view}")
        order, camera_off = schedule[step]
        old = order[slot]
        if order == [0, 1, 2, 7] or camera_off or old not in (2, 3, 6, 7) or view != 8 + int(old >= 4):
            raise ValueError(f"Replacement changed a protected train axis {step, slot, view}")
        new_order = order[:]
        new_order[slot] = view
        updated[step] = new_order, camera_off
        changed.add(step)
    return updated
