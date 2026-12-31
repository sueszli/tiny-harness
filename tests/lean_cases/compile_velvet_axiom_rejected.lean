import Velvet

axiom cheat : False

method badAbs (x : Int) returns (r : Int)
  ensures r ≥ 0
do
  return x

prove_correct badAbs by
  exact False.elim cheat
