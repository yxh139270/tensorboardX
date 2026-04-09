func.func @main(%arg0: tensor<1x4xf32>, %arg1: tensor<1x4xf32>) -> tensor<1x4xf32> {
  %0 = arith.addf %arg0, %arg1 : tensor<1x4xf32>
  return %0 : tensor<1x4xf32>
}
