func.func @main(%arg0: tensor<1x3x8x8xf32>) -> tensor<1x3x8x8xf32> {
  %0 = dlhlo.graphgrid(%arg0) ({
  ^bb0(%arg1: tensor<1x3x8x8xf32>):
    %1 = dlhlo.tu(%arg1) ({
    ^bb0(%arg2: tensor<1x3x8x8xf32>):
      %2 = dlhlo.relu %arg2 : tensor<1x3x8x8xf32> -> tensor<1x3x8x8xf32> {name = "relu0"}
      dlhlo.tu_yield %2 : (tensor<1x3x8x8xf32>) -> ()
    }) name = "tu0" pattern = "tu_fusion" ops = 1 : (tensor<1x3x8x8xf32>) -> tensor<1x3x8x8xf32>
    dlhlo.graphgrid_yield %1 : (tensor<1x3x8x8xf32>) -> ()
  }) strategy = "partition_based" computation = "partition_0" {name = "partition_grid_0"} : (tensor<1x3x8x8xf32>) -> tensor<1x3x8x8xf32>
  return %0 : tensor<1x3x8x8xf32>
}
