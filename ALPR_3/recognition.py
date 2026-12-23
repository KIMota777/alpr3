"""Проверка обычных однострочных российских номеров."""
import re

LAT = 'ABEKMHOPCTYX'
RUS = 'АВЕКМНОРСТУХ'
TO_RUS = str.maketrans(LAT, RUS)


def normalize(value):
    """Проверяем длину и учитываем только сходные по форме знаки."""
    s = value.upper().translate(TO_RUS)
    if len(s) not in (8, 9):
        return ''
    out = []
    for i, char in enumerate(s):
        if i in (0, 4, 5):
            out.append({'0': 'О', '8': 'В'}.get(char, char))
        else:
            out.append({'О': '0', 'В': '8'}.get(char, char))
    result = ''.join(out)
    pattern = rf'[{RUS}][0-9]{{3}}[{RUS}]{{2}}[0-9]{{2,3}}'
    return result if re.fullmatch(pattern, result) else ''
