import Velvet

method brokenInc (x : Int) returns (r : Int)
  ensures r = x + 1
do
  return x

prove_correct brokenInc by
  velvet_vcgen [brokenInc] with finish
