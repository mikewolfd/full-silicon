import BW16InteriorEnergyDefs
namespace BW16Half2
set_option maxRecDepth 16384
set_option maxHeartbeats 12000000

private theorem ePair : shellEnergy shellPairs (shell8Row baseSupport 0) = (960, 9216, 122880) := by decide +kernel
private theorem e0 : shellEnergy (shell8Block [8, 9, 10, 11, 12, 13, 14, 15]) (shell8Row baseSupport 0) = (512, 11264, 376832) := by decide +kernel
private theorem e1 : shellEnergy (shell8Block [4, 5, 6, 7, 12, 13, 14, 15]) (shell8Row baseSupport 0) = (256, 2560, 34816) := by decide +kernel
private theorem e2 : shellEnergy (shell8Block [4, 5, 6, 7, 8, 9, 10, 11]) (shell8Row baseSupport 0) = (256, 2560, 34816) := by decide +kernel
private theorem e3 : shellEnergy (shell8Block [2, 3, 6, 7, 10, 11, 14, 15]) (shell8Row baseSupport 0) = (256, 2560, 34816) := by decide +kernel
private theorem e4 : shellEnergy (shell8Block [2, 3, 6, 7, 8, 9, 12, 13]) (shell8Row baseSupport 0) = (256, 2560, 34816) := by decide +kernel
private theorem e5 : shellEnergy (shell8Block [2, 3, 4, 5, 10, 11, 12, 13]) (shell8Row baseSupport 0) = (256, 2560, 34816) := by decide +kernel
private theorem e6 : shellEnergy (shell8Block [2, 3, 4, 5, 8, 9, 14, 15]) (shell8Row baseSupport 0) = (256, 2560, 34816) := by decide +kernel
private theorem e7 : shellEnergy (shell8Block [1, 3, 5, 7, 9, 11, 13, 15]) (shell8Row baseSupport 0) = (256, 2560, 34816) := by decide +kernel
private theorem e8 : shellEnergy (shell8Block [1, 3, 5, 7, 8, 10, 12, 14]) (shell8Row baseSupport 0) = (256, 2560, 34816) := by decide +kernel
private theorem e9 : shellEnergy (shell8Block [1, 3, 4, 6, 9, 11, 12, 14]) (shell8Row baseSupport 0) = (256, 2560, 34816) := by decide +kernel
private theorem e10 : shellEnergy (shell8Block [1, 3, 4, 6, 8, 10, 13, 15]) (shell8Row baseSupport 0) = (256, 2560, 34816) := by decide +kernel
private theorem e11 : shellEnergy (shell8Block [1, 2, 5, 6, 9, 10, 13, 14]) (shell8Row baseSupport 0) = (256, 2560, 34816) := by decide +kernel
private theorem e12 : shellEnergy (shell8Block [1, 2, 5, 6, 8, 11, 12, 15]) (shell8Row baseSupport 0) = (256, 2560, 34816) := by decide +kernel
private theorem e13 : shellEnergy (shell8Block [1, 2, 4, 7, 9, 10, 12, 15]) (shell8Row baseSupport 0) = (256, 2560, 34816) := by decide +kernel
private theorem e14 : shellEnergy (shell8Block [1, 2, 4, 7, 8, 11, 13, 14]) (shell8Row baseSupport 0) = (256, 2560, 34816) := by decide +kernel
private theorem e15 : shellEnergy (shell8Block [0, 1, 2, 3, 4, 5, 6, 7]) (shell8Row baseSupport 0) = (0, 0, 0) := by decide +kernel
private theorem e16 : shellEnergy (shell8Block [0, 1, 2, 3, 8, 9, 10, 11]) (shell8Row baseSupport 0) = (256, 2560, 34816) := by decide +kernel
private theorem e17 : shellEnergy (shell8Block [0, 1, 2, 3, 12, 13, 14, 15]) (shell8Row baseSupport 0) = (256, 2560, 34816) := by decide +kernel
private theorem e18 : shellEnergy (shell8Block [0, 1, 4, 5, 8, 9, 12, 13]) (shell8Row baseSupport 0) = (256, 2560, 34816) := by decide +kernel
private theorem e19 : shellEnergy (shell8Block [0, 1, 4, 5, 10, 11, 14, 15]) (shell8Row baseSupport 0) = (256, 2560, 34816) := by decide +kernel
private theorem e20 : shellEnergy (shell8Block [0, 1, 6, 7, 8, 9, 14, 15]) (shell8Row baseSupport 0) = (256, 2560, 34816) := by decide +kernel
private theorem e21 : shellEnergy (shell8Block [0, 1, 6, 7, 10, 11, 12, 13]) (shell8Row baseSupport 0) = (256, 2560, 34816) := by decide +kernel
private theorem e22 : shellEnergy (shell8Block [0, 2, 4, 6, 8, 10, 12, 14]) (shell8Row baseSupport 0) = (256, 2560, 34816) := by decide +kernel
private theorem e23 : shellEnergy (shell8Block [0, 2, 4, 6, 9, 11, 13, 15]) (shell8Row baseSupport 0) = (256, 2560, 34816) := by decide +kernel
private theorem e24 : shellEnergy (shell8Block [0, 2, 5, 7, 8, 10, 13, 15]) (shell8Row baseSupport 0) = (256, 2560, 34816) := by decide +kernel
private theorem e25 : shellEnergy (shell8Block [0, 2, 5, 7, 9, 11, 12, 14]) (shell8Row baseSupport 0) = (256, 2560, 34816) := by decide +kernel
private theorem e26 : shellEnergy (shell8Block [0, 3, 4, 7, 8, 11, 12, 15]) (shell8Row baseSupport 0) = (256, 2560, 34816) := by decide +kernel
private theorem e27 : shellEnergy (shell8Block [0, 3, 4, 7, 9, 10, 13, 14]) (shell8Row baseSupport 0) = (256, 2560, 34816) := by decide +kernel
private theorem e28 : shellEnergy (shell8Block [0, 3, 5, 6, 8, 11, 13, 14]) (shell8Row baseSupport 0) = (256, 2560, 34816) := by decide +kernel
private theorem e29 : shellEnergy (shell8Block [0, 3, 5, 6, 9, 10, 12, 15]) (shell8Row baseSupport 0) = (256, 2560, 34816) := by decide +kernel

theorem energyEight : shellEnergy bw16R8Half (shell8Row baseSupport 0) = (8640, 92160, 1474560) := by
  rw [shell8Blocks, shellEnergy_append, ePair, shellEnergy_flat]
  change (960, 9216, 122880) + ([shellEnergy (shell8Block [8, 9, 10, 11, 12, 13, 14, 15]) (shell8Row baseSupport 0), shellEnergy (shell8Block [4, 5, 6, 7, 12, 13, 14, 15]) (shell8Row baseSupport 0), shellEnergy (shell8Block [4, 5, 6, 7, 8, 9, 10, 11]) (shell8Row baseSupport 0), shellEnergy (shell8Block [2, 3, 6, 7, 10, 11, 14, 15]) (shell8Row baseSupport 0), shellEnergy (shell8Block [2, 3, 6, 7, 8, 9, 12, 13]) (shell8Row baseSupport 0), shellEnergy (shell8Block [2, 3, 4, 5, 10, 11, 12, 13]) (shell8Row baseSupport 0), shellEnergy (shell8Block [2, 3, 4, 5, 8, 9, 14, 15]) (shell8Row baseSupport 0), shellEnergy (shell8Block [1, 3, 5, 7, 9, 11, 13, 15]) (shell8Row baseSupport 0), shellEnergy (shell8Block [1, 3, 5, 7, 8, 10, 12, 14]) (shell8Row baseSupport 0), shellEnergy (shell8Block [1, 3, 4, 6, 9, 11, 12, 14]) (shell8Row baseSupport 0), shellEnergy (shell8Block [1, 3, 4, 6, 8, 10, 13, 15]) (shell8Row baseSupport 0), shellEnergy (shell8Block [1, 2, 5, 6, 9, 10, 13, 14]) (shell8Row baseSupport 0), shellEnergy (shell8Block [1, 2, 5, 6, 8, 11, 12, 15]) (shell8Row baseSupport 0), shellEnergy (shell8Block [1, 2, 4, 7, 9, 10, 12, 15]) (shell8Row baseSupport 0), shellEnergy (shell8Block [1, 2, 4, 7, 8, 11, 13, 14]) (shell8Row baseSupport 0), shellEnergy (shell8Block [0, 1, 2, 3, 4, 5, 6, 7]) (shell8Row baseSupport 0), shellEnergy (shell8Block [0, 1, 2, 3, 8, 9, 10, 11]) (shell8Row baseSupport 0), shellEnergy (shell8Block [0, 1, 2, 3, 12, 13, 14, 15]) (shell8Row baseSupport 0), shellEnergy (shell8Block [0, 1, 4, 5, 8, 9, 12, 13]) (shell8Row baseSupport 0), shellEnergy (shell8Block [0, 1, 4, 5, 10, 11, 14, 15]) (shell8Row baseSupport 0), shellEnergy (shell8Block [0, 1, 6, 7, 8, 9, 14, 15]) (shell8Row baseSupport 0), shellEnergy (shell8Block [0, 1, 6, 7, 10, 11, 12, 13]) (shell8Row baseSupport 0), shellEnergy (shell8Block [0, 2, 4, 6, 8, 10, 12, 14]) (shell8Row baseSupport 0), shellEnergy (shell8Block [0, 2, 4, 6, 9, 11, 13, 15]) (shell8Row baseSupport 0), shellEnergy (shell8Block [0, 2, 5, 7, 8, 10, 13, 15]) (shell8Row baseSupport 0), shellEnergy (shell8Block [0, 2, 5, 7, 9, 11, 12, 14]) (shell8Row baseSupport 0), shellEnergy (shell8Block [0, 3, 4, 7, 8, 11, 12, 15]) (shell8Row baseSupport 0), shellEnergy (shell8Block [0, 3, 4, 7, 9, 10, 13, 14]) (shell8Row baseSupport 0), shellEnergy (shell8Block [0, 3, 5, 6, 8, 11, 13, 14]) (shell8Row baseSupport 0), shellEnergy (shell8Block [0, 3, 5, 6, 9, 10, 12, 15]) (shell8Row baseSupport 0)]).sum = _
  rw [e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15, e16, e17, e18, e19, e20, e21, e22, e23, e24, e25, e26, e27, e28, e29]
  decide +kernel

end BW16Half2
