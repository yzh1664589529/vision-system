"""Display identifiers for component regions, without changing recipe indices."""


def region_numbers(program):
    numbers = {}
    for component in program.components if program else ():
        if not component.window_indices:
            continue
        # The first global window index remains stable in camera/step subsets.
        group = component.window_indices[0]
        for position, index in enumerate(component.window_indices, 1):
            numbers[index] = (group, position)
    return numbers


def region_label(index, numbers, *, overlay=False):
    pair = numbers.get(index)
    if pair is None:
        return f"ROI {index}" if overlay else str(index)
    group, region = pair
    return (f"ROI {index} [G{group}:R{region}]" if overlay
            else f"{group}.{region} / #{index}")
