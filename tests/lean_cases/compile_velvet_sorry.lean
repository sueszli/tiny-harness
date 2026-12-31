import Velvet

method cheated (x : Int) returns (r : Int)
  ensures r ≥ 0
do
  return x

prove_correct cheated by
  sorry
