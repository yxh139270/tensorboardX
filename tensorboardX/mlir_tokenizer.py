DELIMITER_PAIRS = {
    '(': ')',
    '{': '}',
    '[': ']',
    '<': '>',
}


def _is_closing_delimiter(text, index, ch):
    if ch == '>' and index > 0 and text[index - 1] == '-':
        return False
    return True


def split_top_level(text, delimiter):
    parts = []
    start = 0
    stack = []
    for index, ch in enumerate(text):
        if ch in DELIMITER_PAIRS:
            stack.append(DELIMITER_PAIRS[ch])
        elif stack and ch == stack[-1] and _is_closing_delimiter(text, index, ch):
            stack.pop()
        elif ch == delimiter and not stack:
            part = text[start:index].strip()
            if part:
                parts.append(part)
            start = index + 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def find_matching_brace(text, start_index):
    stack = []
    for index in range(start_index, len(text)):
        ch = text[index]
        if ch in DELIMITER_PAIRS:
            stack.append(DELIMITER_PAIRS[ch])
        elif stack and ch == stack[-1] and _is_closing_delimiter(text, index, ch):
            stack.pop()
            if not stack:
                return index
    raise ValueError('unmatched delimiter starting at {}'.format(start_index))
