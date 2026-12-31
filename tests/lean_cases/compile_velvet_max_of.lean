import Velvet

method maxOf (a b : Int) returns (r : Int)
  ensures r ≥ a ∧ r ≥ b
do
  return if a ≥ b then a else b

prove_correct maxOf by
  velvet_vcgen [maxOf] with finish
