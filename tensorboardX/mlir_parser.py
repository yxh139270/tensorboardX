import re
from dataclasses import dataclass, field

from .mlir_tokenizer import find_matching_brace, split_top_level


@dataclass
class ParsedValue:
    name: str
    type_text: str = ''


@dataclass
class ParsedBlock:
    arguments: list = field(default_factory=list)
    operations: list = field(default_factory=list)


@dataclass
class ParsedRegion:
    blocks: list = field(default_factory=list)


@dataclass
class ParsedOperation:
    name: str
    result_names: list = field(default_factory=list)
    result_count: int = 0
    attributes_text: str = ''
    type_text: str = ''
    operand_text: str = ''
    regions: list = field(default_factory=list)
    attributes: dict = field(default_factory=dict)


@dataclass
class ParsedFunction:
    name: str
    arguments: list = field(default_factory=list)
    result_types: list = field(default_factory=list)
    body: ParsedBlock = field(default_factory=ParsedBlock)


@dataclass
class ParsedModule:
    functions: list = field(default_factory=list)


def _find_matching_paren(text, start_index):
    depth = 0
    for index in range(start_index, len(text)):
        ch = text[index]
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
            if depth == 0:
                return index
    raise ValueError('unmatched parenthesis starting at {}'.format(start_index))


def _find_top_level_token(text, token):
    stack = []
    delimiters = {'(': ')', '[': ']', '{': '}', '<': '>'}
    index = 0
    while index < len(text):
        ch = text[index]
        if not stack and text.startswith(token, index):
            return index
        if ch in delimiters:
            stack.append(delimiters[ch])
        elif stack and ch == stack[-1]:
            stack.pop()
        index += 1
    return -1


def _find_top_level_colon(text):
    stack = []
    delimiters = {'(': ')', '[': ']', '{': '}', '<': '>'}
    for index, ch in enumerate(text):
        if ch in delimiters:
            stack.append(delimiters[ch])
        elif stack and ch == stack[-1]:
            stack.pop()
        elif ch == ':' and not stack:
            return index
    return -1


def _split_top_level_lines(text):
    ops = []
    start = 0
    segment_start_line = 1
    line_no = 1
    stack = []
    delimiters = {'(': ')', '[': ']', '{': '}', '<': '>'}
    for index, ch in enumerate(text):
        if ch in delimiters:
            stack.append(delimiters[ch])
        elif stack and ch == stack[-1]:
            stack.pop()
        elif ch == '\n' and not stack:
            op_text = text[start:index].strip()
            if op_text:
                ops.append((op_text, segment_start_line))
            start = index + 1
            segment_start_line = line_no + 1
        if ch == '\n':
            line_no += 1
    tail = text[start:].strip()
    if tail:
        ops.append((tail, segment_start_line))
    return ops


def _parse_value(value_text):
    if ':' not in value_text:
        return ParsedValue(name=value_text.strip(), type_text='')
    name, type_text = value_text.split(':', 1)
    return ParsedValue(name=name.strip(), type_text=type_text.strip())


def _parse_arguments(args_text):
    arguments = []
    for arg in split_top_level(args_text.strip(), ','):
        if arg:
            arguments.append(_parse_value(arg))
    return arguments


def _parse_result_types(result_text):
    result_text = result_text.strip()
    if not result_text:
        return []
    if result_text.startswith('(') and result_text.endswith(')'):
        inner = result_text[1:-1].strip()
        return split_top_level(inner, ',') if inner else []
    return [result_text]


def _parse_block_arguments(block_header):
    lparen = block_header.find('(')
    if lparen == -1:
        return []
    rparen = _find_matching_paren(block_header, lparen)
    return _parse_arguments(block_header[lparen + 1:rparen])


def _extract_operation_metadata(attributes_text):
    metadata = {}
    if not attributes_text:
        return metadata
    for entry in split_top_level(attributes_text, ','):
        if '=' not in entry:
            continue
        key, raw_value = entry.split('=', 1)
        key = key.strip()
        value = raw_value.strip()
        if value.startswith('"') and value.endswith('"'):
            value = value[1:-1]
        if key in ('name', 'sym_name', 'opName', 'pattern', 'strategy', 'computation'):
            metadata[key] = value
    return metadata


def _extract_inline_metadata(text):
    metadata = {}
    if not text:
        return metadata

    name_match = re.search(r'name\s*=\s*"([^"]+)"', text)
    if name_match:
        metadata['name'] = name_match.group(1)

    sym_name_match = re.search(r'sym_name\s*=\s*"([^"]+)"', text)
    if sym_name_match:
        metadata['sym_name'] = sym_name_match.group(1)

    op_name_match = re.search(r'opName\s*=\s*"([^"]+)"', text)
    if op_name_match:
        metadata['opName'] = op_name_match.group(1)

    return metadata


def _looks_like_attribute_block(text):
    entries = split_top_level(text, ',')
    if not entries:
        return False
    for entry in entries:
        if '=' not in entry:
            return False
    return True


def _parse_operation(statement, func_name=None, line_no=None):
    line = statement.strip()
    original_line = line
    try:
        result_names = []
        result_count = 0
        if '=' in line:
            lhs, rhs = line.split('=', 1)
            lhs = lhs.strip()
            if lhs.startswith('%'):
                if ':' in lhs:
                    base_name, count_text = lhs.rsplit(':', 1)
                    if count_text.isdigit():
                        result_count = int(count_text)
                        result_names = ['{}#{}'.format(base_name, i) for i in range(result_count)]
                    else:
                        result_names = [lhs]
                        result_count = 1
                else:
                    result_names = [lhs]
                    result_count = 1
                line = rhs.strip()

        name_match = re.match(r'^([^\s({]+)', line)
        if not name_match:
            raise ValueError('operation name not found')

        op_name = name_match.group(1).strip('"')
        if '<' in op_name:
            op_name = op_name.split('<', 1)[0]
        remainder = line[name_match.end():].strip()

        operand_text = ''
        if remainder.startswith('('):
            operand_end = _find_matching_paren(remainder, 0)
            operand_text = remainder[1:operand_end].strip()
            remainder = remainder[operand_end + 1:].strip()

        region_text = ''
        if remainder.startswith('('):
            possible_region_end = _find_matching_paren(remainder, 0)
            possible_region_inner = remainder[1:possible_region_end].strip()
            if possible_region_inner.startswith('{'):
                region_text = possible_region_inner
                remainder = remainder[possible_region_end + 1:].strip()

        attributes_text = ''
        if remainder.startswith('{'):
            attr_end = find_matching_brace(remainder, 0)
            attributes_text = remainder[1:attr_end].strip()
            remainder = remainder[attr_end + 1:].strip()

        if not region_text:
            region_start = _find_top_level_token(remainder, '{')
            if region_start != -1:
                brace_end = find_matching_brace(remainder, region_start)
                brace_inner = remainder[region_start + 1:brace_end].strip()
                if '^bb' in brace_inner or ('\n' in brace_inner and not _looks_like_attribute_block(brace_inner)):
                    region_text = remainder[region_start:brace_end + 1].strip()
                    remainder = (remainder[:region_start] + ' ' + remainder[brace_end + 1:]).strip()
                else:
                    trailing_attrs = brace_inner
                    if attributes_text:
                        attributes_text = attributes_text + ', ' + trailing_attrs
                    else:
                        attributes_text = trailing_attrs
                    remainder = (remainder[:region_start] + ' ' + remainder[brace_end + 1:]).strip()

        type_text = ''
        inline_text = remainder
        colon = _find_top_level_colon(remainder)
        if colon != -1:
            inline_text = remainder[:colon].strip()
            type_text = remainder[colon + 1:].strip()
        elif remainder.startswith(':'):
            type_text = remainder[1:].strip()
        else:
            type_text = remainder

        if not operand_text and inline_text:
            inferred_operands = _extract_operands_from_inline(inline_text)
            if inferred_operands:
                operand_text = ', '.join(inferred_operands)
                inline_text = ''

        if inline_text and '=' in inline_text:
            if attributes_text:
                attributes_text = attributes_text + ', ' + inline_text
            else:
                attributes_text = inline_text

        regions = []
        if region_text:
            regions.append(_parse_region(region_text, func_name=func_name))

        metadata = _extract_operation_metadata(attributes_text)
        metadata.update(_extract_inline_metadata(inline_text + ' ' + attributes_text + ' ' + type_text))

        return ParsedOperation(
            name=op_name,
            result_names=result_names,
            result_count=result_count,
            attributes_text=attributes_text,
            type_text=type_text,
            operand_text=operand_text,
            regions=regions,
            attributes=metadata,
        )
    except Exception as e:
        scope = func_name or '<unknown>'
        snippet = original_line.replace('\n', ' ')[:120]
        if line_no is None:
            message = "failed to parse operation in function '{}' near '{}'".format(scope, snippet)
        else:
            message = "failed to parse operation in function '{}' at line {} near '{}'".format(
                scope,
                line_no,
                snippet,
            )
        raise ValueError(message) from e


def _extract_operands_from_inline(text):
    if not text:
        return []
    return re.findall(r'%[A-Za-z0-9_.$#-]+', text)


def _find_top_level_block_headers(region_body):
    headers = []
    delimiters = {'(': ')', '[': ']', '{': '}', '<': '>'}
    stack = []
    index = 0
    while index < len(region_body):
        ch = region_body[index]
        if ch in delimiters:
            stack.append(delimiters[ch])
        elif stack and ch == stack[-1]:
            stack.pop()
        elif not stack and region_body.startswith('^bb', index):
            lparen = region_body.find('(', index)
            if lparen == -1:
                colon = region_body.find(':', index)
            else:
                rparen = _find_matching_paren(region_body, lparen)
                colon = region_body.find(':', rparen)
            if colon == -1:
                break
            header = region_body[index:colon + 1].strip()
            headers.append((index, colon + 1, header))
            index = colon
        index += 1
    return headers


def _parse_region(region_text, func_name=None):
    region_text = region_text.strip()
    if not region_text.startswith('{'):
        return ParsedRegion()
    end = find_matching_brace(region_text, 0)
    region_body = region_text[1:end].strip()

    block_headers = _find_top_level_block_headers(region_body)
    if not block_headers:
        return ParsedRegion(blocks=[_parse_block(region_body, func_name=func_name)])

    blocks = []
    for index, (_, header_end, block_header) in enumerate(block_headers):
        next_start = block_headers[index + 1][0] if index + 1 < len(block_headers) else len(region_body)
        block_body = region_body[header_end:next_start]
        parsed = _parse_block(block_body, func_name=func_name)
        parsed.arguments = _parse_block_arguments(block_header)
        blocks.append(parsed)
    return ParsedRegion(blocks=blocks)


def _parse_block(body_text, func_name=None):
    operations = []
    for statement, line_no in _split_top_level_lines(body_text):
        stripped = statement.strip()
        if not stripped or stripped.startswith('^bb'):
            continue
        operations.append(_parse_operation(stripped, func_name=func_name, line_no=line_no))
    return ParsedBlock(operations=operations)


def _find_function_body_start(text, search_start):
    index = search_start
    delimiters = {'(': ')', '[': ']', '<': '>'}
    stack = []
    while index < len(text):
        ch = text[index]
        if ch == '{' and not stack:
            return index
        elif ch in delimiters:
            stack.append(delimiters[ch])
        elif stack and ch == stack[-1]:
            stack.pop()
        index += 1
    raise ValueError('function body not found')


def _parse_function(text, start_index):
    header_text = text[start_index:]
    name = '<unknown>'
    try:
        name_match = re.match(r'func\.func\s+@([A-Za-z0-9_.$-]+)\s*\(', header_text)
        if not name_match:
            raise ValueError('invalid function header')
        name = name_match.group(1)
        args_start = start_index + name_match.end() - 1
        args_end = _find_matching_paren(text, args_start)
        args_text = text[args_start + 1:args_end]
        arguments = _parse_arguments(args_text)

        body_start = _find_function_body_start(text, args_end + 1)
        body_end = find_matching_brace(text, body_start)

        signature_tail = text[args_end + 1:body_start].strip()
        arrow_index = _find_top_level_token(signature_tail, '->')
        if arrow_index != -1:
            result_text = signature_tail[arrow_index + 2:].strip()
        else:
            result_text = ''

        body_text = text[body_start + 1:body_end]
        func = ParsedFunction(
            name=name,
            arguments=arguments,
            result_types=_parse_result_types(result_text),
            body=_parse_block(body_text, func_name=name),
        )
        return func, body_end + 1
    except Exception as e:
        line_no = text[:start_index].count('\n') + 1
        snippet = header_text.replace('\n', ' ')[:120]
        raise ValueError(
            "failed to parse function '{}' at line {} near '{}'".format(
                name,
                line_no,
                snippet,
            )
        ) from e


def parse_mlir_text(text):
    module = ParsedModule()
    index = 0
    while True:
        func_start = text.find('func.func', index)
        if func_start == -1:
            break
        func, index = _parse_function(text, func_start)
        module.functions.append(func)
    if not module.functions:
        raise ValueError("failed to parse MLIR at line 1 near 'func.func': no function definition found")
    return module
