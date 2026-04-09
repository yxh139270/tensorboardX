from pathlib import Path

import pytest

from tensorboardX import SummaryWriter
from tensorboardX.mlir_graph import load_mlir_graph


def test_load_basic_mlir_graph_builds_graphdef():
    graph = load_mlir_graph('tests/mlir_samples/basic.mlir')
    node_names = [node.name for node in graph.node]
    node_ops = [node.op for node in graph.node]
    edges = sum(len(node.input) for node in graph.node)

    assert any(name.endswith('arg_arg0') for name in node_names)
    assert 'arith.addf' in node_ops
    assert 'func.return' not in node_ops
    assert len(graph.node) == 3
    assert edges == 2


def test_region_ops_are_namespaced_for_tensorboard_scope():
    graph = load_mlir_graph('tests/mlir_samples/dlhlo_region.mlir')
    node_names = [node.name for node in graph.node]

    assert any('/tu0/' in name for name in node_names)
    assert any('/partition_grid_0/' in name for name in node_names)


def test_summary_writer_add_mlir_graph_writes_event(tmp_path):
    logdir = tmp_path / 'runs'
    with SummaryWriter(logdir=str(logdir)) as writer:
        writer.add_mlir_graph('tests/mlir_samples/basic.mlir')

    files = list(Path(logdir).glob('events*'))
    assert files, 'expected tensorboard event file to be created'


def test_multi_result_values_are_mapped_without_crash(tmp_path):
    mlir = tmp_path / 'multi.mlir'
    mlir.write_text(
        'func.func @main(%arg0: tensor<1xf32>) -> tensor<1xf32> {\n'
        '  %0:2 = "test.split"(%arg0) : (tensor<1xf32>) -> (tensor<1xf32>, tensor<1xf32>)\n'
        '  %1 = arith.addf %0#0, %0#1 : tensor<1xf32>\n'
        '  return %1 : tensor<1xf32>\n'
        '}\n',
        encoding='utf-8',
    )
    graph = load_mlir_graph(str(mlir))
    add_nodes = [node for node in graph.node if node.op == 'arith.addf']
    assert add_nodes
    add_node = add_nodes[0]
    assert len(add_node.input) == 2
    assert add_node.input[0] != add_node.input[1]


def test_region_operation_node_is_emitted():
    graph = load_mlir_graph('tests/mlir_samples/dlhlo_region.mlir')
    assert any(node.op == 'dlhlo.graphgrid' for node in graph.node)
    assert any(node.op == 'dlhlo.tu' for node in graph.node)


def test_load_mlir_graph_raises_for_missing_file():
    with pytest.raises((FileNotFoundError, OSError)):
        load_mlir_graph('tests/mlir_samples/not_exists.mlir')


def test_parse_error_contains_function_and_snippet(tmp_path):
    broken = tmp_path / 'broken.mlir'
    broken.write_text(
        'func.func @main(%arg0: tensor<1xf32>) -> tensor<1xf32> {\n'
        '  %0 =\n'
        '  return %arg0 : tensor<1xf32>\n'
        '}\n',
        encoding='utf-8',
    )
    with pytest.raises(ValueError) as exc:
        load_mlir_graph(str(broken))
    message = str(exc.value)
    assert "function 'main'" in message
    assert 'line' in message
    assert '%0 =' in message


def test_module_wrapped_function_is_supported(tmp_path):
    wrapped = tmp_path / 'wrapped.mlir'
    wrapped.write_text(
        'module {\n'
        '  func.func @main(%arg0: tensor<1xf32>) -> tensor<1xf32> {\n'
        '    %0 = arith.addf %arg0, %arg0 : tensor<1xf32>\n'
        '    return %0 : tensor<1xf32>\n'
        '  }\n'
        '}\n',
        encoding='utf-8',
    )
    graph = load_mlir_graph(str(wrapped))
    assert any(node.op == 'arith.addf' for node in graph.node)


def test_region_scope_does_not_leak_ssa_bindings(tmp_path):
    sample = tmp_path / 'scope.mlir'
    sample.write_text(
        'func.func @main(%arg0: tensor<1xf32>, %arg1: tensor<1xf32>) -> tensor<1xf32> {\n'
        '  %0 = arith.addf %arg0, %arg1 : tensor<1xf32>\n'
        '  %1 = dlhlo.graphgrid(%arg0) ({\n'
        '  ^bb0(%arg2: tensor<1xf32>):\n'
        '    %0 = dlhlo.relu %arg2 : tensor<1xf32> -> tensor<1xf32>\n'
        '    dlhlo.graphgrid_yield %0 : (tensor<1xf32>) -> ()\n'
        '  }) {name = "grid0"} : (tensor<1xf32>) -> tensor<1xf32>\n'
        '  %2 = arith.addf %0, %1 : tensor<1xf32>\n'
        '  return %2 : tensor<1xf32>\n'
        '}\n',
        encoding='utf-8',
    )
    graph = load_mlir_graph(str(sample))
    add_nodes = [node for node in graph.node if node.op == 'arith.addf']
    assert len(add_nodes) == 2
    final_add = add_nodes[-1]
    assert any('main/arith_addf_0' in item for item in final_add.input)


def test_graph_build_fails_on_unresolved_operand(tmp_path):
    bad = tmp_path / 'bad_operand.mlir'
    bad.write_text(
        'func.func @main(%arg0: tensor<1xf32>) -> tensor<1xf32> {\n'
        '  %0 = arith.addf %arg0, %missing : tensor<1xf32>\n'
        '  return %0 : tensor<1xf32>\n'
        '}\n',
        encoding='utf-8',
    )
    with pytest.raises(ValueError) as exc:
        load_mlir_graph(str(bad))
    assert 'unresolved operand' in str(exc.value)


def test_region_input_fails_fast_on_unresolved_operand(tmp_path):
    bad_region = tmp_path / 'bad_region_operand.mlir'
    bad_region.write_text(
        'func.func @main(%arg0: tensor<1xf32>) -> tensor<1xf32> {\n'
        '  %0 = dlhlo.graphgrid(%missing) ({\n'
        '  ^bb0(%arg1: tensor<1xf32>):\n'
        '    %1 = dlhlo.relu %arg1 : tensor<1xf32> -> tensor<1xf32>\n'
        '    dlhlo.graphgrid_yield %1 : (tensor<1xf32>) -> ()\n'
        '  }) {name = "grid0"} : (tensor<1xf32>) -> tensor<1xf32>\n'
        '  return %0 : tensor<1xf32>\n'
        '}\n',
        encoding='utf-8',
    )
    with pytest.raises(ValueError) as exc:
        load_mlir_graph(str(bad_region))
    assert 'unresolved operand' in str(exc.value)


def test_parse_fails_when_no_function_definition(tmp_path):
    no_func = tmp_path / 'nofunc.mlir'
    no_func.write_text(
        'module {\n'
        '  %0 = arith.addf %arg0, %arg1 : tensor<1xf32>\n'
        '}\n',
        encoding='utf-8',
    )
    with pytest.raises(ValueError) as exc:
        load_mlir_graph(str(no_func))
    assert 'no function definition found' in str(exc.value)
