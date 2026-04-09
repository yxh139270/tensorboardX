from .mlir_parser import parse_mlir_text
from .mlir_tokenizer import split_top_level
from .proto.attr_value_pb2 import AttrValue
from .proto.graph_pb2 import GraphDef
from .proto.node_def_pb2 import NodeDef
from .proto.versions_pb2 import VersionDef


def load_mlir_graph(path):
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()
    module = parse_mlir_text(text)
    return convert_module_to_graphdef(module)


def _extract_operands(operand_text):
    if not operand_text:
        return []
    operands = []
    for part in split_top_level(operand_text, ','):
        candidate = part.strip()
        if candidate.startswith('%'):
            operands.append(candidate)
    return operands


def _resolve_operand_source(operand, producer_map, op_name, namespace):
    if operand in producer_map:
        return producer_map[operand]
    raise ValueError(
        "unresolved operand '{}' for op '{}' in scope '{}'".format(
            operand,
            op_name,
            namespace,
        )
    )


def _node_name_for_op(namespace, op_name, op_index):
    op_part = op_name.replace('.', '_').replace('"', '')
    return '{}/{}_{}'.format(namespace, op_part, op_index)


def _make_variable_node(node_name, type_text=''):
    return NodeDef(
        name=node_name.encode('utf_8'),
        op='Variable',
        input=[],
        attr={'parameters': AttrValue(s=type_text.encode('utf_8'))},
    )


def _make_result_node(node_name, source_name):
    return NodeDef(
        name=node_name.encode('utf_8'),
        op='Identity',
        input=[source_name],
        attr={'parameters': AttrValue(s=b'')},
    )


def _find_region_return_operands(region):
    for block in region.blocks:
        for op in reversed(block.operations):
            if (
                op.name == 'return'
                or op.name.endswith('.return')
                or op.name.endswith('.yield')
                or op.name.endswith('_yield')
            ):
                operands = _extract_operands(op.operand_text)
                if operands:
                    return operands
                if ':' in op.type_text:
                    head = op.type_text.split(':', 1)[0].strip()
                else:
                    head = op.type_text.strip()
                if not head:
                    return []
                return [item for item in _extract_operands(head) if item.startswith('%')]
    return []


def _walk_block(block, namespace, nodes, producer_map, counter):
    for block_arg in block.arguments:
        if block_arg.name in producer_map:
            continue
        block_arg_clean = block_arg.name.lstrip('%')
        block_arg_node = '{}/arg_{}'.format(namespace, block_arg_clean)
        nodes.append(_make_variable_node(block_arg_node, block_arg.type_text))
        producer_map[block_arg.name] = block_arg_node

    for op in block.operations:
        if (
            op.name == 'return'
            or op.name.endswith('.return')
            or op.name.endswith('.yield')
            or op.name.endswith('_yield')
        ):
            continue

        if op.regions:
            scope_name = op.attributes.get('name') or op.attributes.get('sym_name') or '{}_scope_{}'.format(
                op.name.replace('.', '_'),
                counter[0],
            )
            child_namespace = '{}/{}'.format(namespace, scope_name)

            operand_sources = {}
            operands = _extract_operands(op.operand_text)
            for idx, operand in enumerate(operands):
                operand_sources[idx] = _resolve_operand_source(operand, producer_map, op.name, namespace)

            op_node_name = _node_name_for_op(namespace, op.name, counter[0])
            counter[0] += 1
            op_node = NodeDef(
                name=op_node_name.encode('utf_8'),
                op=op.name,
                input=[operand_sources[idx] for idx in sorted(operand_sources.keys())],
                attr={'parameters': AttrValue(s=op.attributes_text.encode('utf_8'))},
            )
            nodes.append(op_node)

            region_maps = []

            for region in op.regions:
                for child_block in region.blocks:
                    local_map = dict(producer_map)
                    block_operands = _extract_operands(op.operand_text)
                    if len(child_block.arguments) > len(block_operands):
                        raise ValueError(
                            "region block in op '{}' expects {} arguments but only {} operands provided".format(
                                op.name,
                                len(child_block.arguments),
                                len(block_operands),
                            )
                        )
                    for idx, block_arg in enumerate(child_block.arguments):
                        if idx in operand_sources:
                            local_map[block_arg.name] = operand_sources[idx]
                    _walk_block(child_block, child_namespace, nodes, local_map, counter)
                    region_maps.append(local_map)

            region_return_operands = []
            for region in op.regions:
                region_return_operands = _find_region_return_operands(region)
                if region_return_operands:
                    break

            for output_idx, result_name in enumerate(op.result_names):
                if output_idx < len(region_return_operands):
                    ret_operand = region_return_operands[output_idx]
                    resolved = None
                    for region_map in region_maps:
                        if ret_operand in region_map:
                            resolved = region_map[ret_operand]
                            break
                    if resolved is None and ret_operand in producer_map:
                        resolved = producer_map[ret_operand]
                    if resolved is None:
                        raise ValueError(
                            "unable to resolve region return operand '{}' for op '{}' in scope '{}'".format(
                                ret_operand,
                                op.name,
                                namespace,
                            )
                        )
                    if len(op.result_names) <= 1:
                        producer_map[result_name] = resolved
                    else:
                        result_node_name = '{}/result_{}_{}'.format(namespace, counter[0], output_idx)
                        counter[0] += 1
                        nodes.append(_make_result_node(result_node_name, resolved))
                        producer_map[result_name] = result_node_name
                        if '#' in result_name:
                            base_name = result_name.rsplit('#', 1)[0]
                            if base_name not in producer_map:
                                producer_map[base_name] = result_node_name
            continue

        node_name = _node_name_for_op(namespace, op.name, counter[0])
        counter[0] += 1

        inputs = []
        for operand in _extract_operands(op.operand_text):
            inputs.append(_resolve_operand_source(operand, producer_map, op.name, namespace))

        node = NodeDef(
            name=node_name.encode('utf_8'),
            op=op.name,
            input=inputs,
            attr={'parameters': AttrValue(s=op.attributes_text.encode('utf_8'))},
        )
        nodes.append(node)

        for output_idx, result_name in enumerate(op.result_names):
            if len(op.result_names) <= 1:
                producer_map[result_name] = node_name
                continue

            result_node_name = '{}/result_{}_{}'.format(namespace, counter[0], output_idx)
            counter[0] += 1
            nodes.append(_make_result_node(result_node_name, node_name))
            producer_map[result_name] = result_node_name
            if '#' in result_name:
                base_name = result_name.rsplit('#', 1)[0]
                if base_name not in producer_map:
                    producer_map[base_name] = result_node_name


def convert_module_to_graphdef(module):
    nodes = []
    counter = [0]
    for func in module.functions:
        producer_map = {}

        for arg in func.arguments:
            arg_clean = arg.name.lstrip('%')
            arg_node_name = '{}/arg_{}'.format(func.name, arg_clean)
            nodes.append(_make_variable_node(arg_node_name, arg.type_text))
            producer_map[arg.name] = arg_node_name

        _walk_block(func.body, func.name, nodes, producer_map, counter)

    return GraphDef(node=nodes, versions=VersionDef(producer=22))
