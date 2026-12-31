import Velvet

method positiveDouble (x : Int) returns (r : Int)
  requires x > 0
  ensures r = x + x ∧ r > 0
do
  return x + x

prove_correct positiveDouble by
  velvet_vcgen [positiveDouble] with finish
