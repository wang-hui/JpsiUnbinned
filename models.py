"""One change per variation around the S1c nominal model."""
NOMINAL = 'S1c'
GROUPS = {
    'S1': ('S1a', 'S1b', 'R6'),
    'S2': ('S2',),
    'S3': ('S3a', 'S3b'),
    'S4': ('S4a', 'S4b'),
    'S5': ('S5',),
}
ALL = (NOMINAL,) + sum(GROUPS.values(), ())
SCHEMA = '2022-S1c-v1'


def expand(names):
    choices = {'all': ALL, 'nominal': (NOMINAL,), 'systematics': ALL[1:], **GROUPS}
    selected = set()
    for name in names:
        if name not in ALL and name not in choices:
            raise ValueError(f'Unknown model {name}')
        selected.update(choices.get(name, (name,)))
    return [name for name in ALL if name in selected]


def identical_s4(midpoint):
    return 'S4a' if midpoint > 35 else 'S4b'
