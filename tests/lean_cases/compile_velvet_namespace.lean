import Velvet

namespace MathOps
method absVal (x : Int) returns (r : Int)
  ensures r ≥ 0 ∧ (r = x ∨ r = -x)
do
  return if x ≥ 0 then x else -x

prove_correct absVal by
  velvet_vcgen [absVal] with finish
end MathOps
